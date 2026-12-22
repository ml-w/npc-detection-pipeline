"""Pluggable PACS adapters: DICOMweb, Orthanc REST, DIMSE, Hybrid, and offline Mock."""
from __future__ import annotations

import io
import os
import re
import shutil
import socket
import struct
import tempfile
import time
import uuid
import zipfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence
from urllib.parse import quote

import requests

from pacs.config import PacsProfile
from pacs.models import (
    HealthCheckResult,
    PacsAuthError,
    PacsConnectionError,
    PacsError,
    PacsWriteDisabledError,
    PullResult,
    PushResult,
    SeriesSummary,
    StudySummary,
)
from pacs.phi import get_pacs_logger, redact_phi_value

_logger = get_pacs_logger(__name__)

_PID_MARKER = ".npc_pid"
_PYNETDICOM_HINT = "DIMSE requires pynetdicom. Install with: pip install -e '.[pacs]'"
_UID_ROOT = "1.2.826.0.1.3680043.8.498"
_MAX_ORTHANC_SHARED_TAGS_SERIES = 40


def _make_pull_dir(dest_dir: Optional[Path] = None) -> tuple[Path, bool]:
    """Create a pull directory; returns ``(path, ephemeral)``."""
    if dest_dir is not None:
        d = Path(dest_dir)
        d.mkdir(parents=True, exist_ok=True)
        return d, False
    d = Path(tempfile.mkdtemp(prefix="npc_pacs_pull_"))
    try:
        (d / _PID_MARKER).write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass
    return d, True


def _is_t2w_fs_series(series_desc: str, protocol_name: str) -> bool:
    """Delegate T2w-fs detection to ``inference_api._is_t2w_fs``."""
    from inference_api import _is_t2w_fs

    return bool(_is_t2w_fs(series_desc or "", protocol_name or ""))


def _score_and_sort_series(
    series_list: list[SeriesSummary],
    extra_tags_by_uid: Optional[dict[str, Mapping[str, Any]]] = None,
) -> list[SeriesSummary]:
    """Score every series using Tier-1 + optional Tier-2 tags and sort best-first."""
    from pacs.series_ranking import rank_series, score_t2w_fs_series

    for sr in series_list:
        tags: dict[str, Any] = {
            "SeriesDescription": sr.series_description,
            "ProtocolName": sr.protocol_name,
            "Modality": sr.modality,
            "BodyPartExamined": sr.body_part_examined,
            "NumberOfSeriesRelatedInstances": sr.num_instances,
        }
        extra = (extra_tags_by_uid or {}).get(sr.series_instance_uid)
        if extra:
            for k, v in extra.items():
                if v is None or v == "":
                    continue
                if k in tags and tags[k] not in (None, "", 0):
                    continue
                tags[k] = v
        res = score_t2w_fs_series(tags)
        sr.t2w_fs_score = res.score
        sr.rank_tier = res.tier
        sr.rank_reasons = list(res.reasons)
        sr.plane = res.plane
        sr.is_post_contrast = res.is_post_contrast
        sr.is_t2w_fs = res.is_t2w_fs

    return rank_series(series_list)


def _maybe_extract_dixon_water(pull_res: PullResult) -> PullResult:
    """Extract only Water images when a pulled series contains mixed DIXON contrasts."""
    if not pull_res.files or pull_res.extracted_contrast:
        return pull_res
    try:
        from pacs.dixon import extract_dixon_water_series
    except ImportError:
        return pull_res

    out_dir = Path(pull_res.dicom_dir) / "dixon_water"
    try:
        res = extract_dixon_water_series(pull_res.files, out_dir)
    except Exception as exc:
        _logger.warning(
            "DIXON water extraction failed for series %s (%s); keeping original files.",
            pull_res.series_instance_uid,
            exc,
        )
        return pull_res

    if not res.extracted or not res.files:
        return pull_res

    _logger.info(
        "Extracted %d/%d DIXON %s file(s) (contrasts=%s) for series %s",
        len(res.files),
        res.total_input_files or len(pull_res.files),
        res.contrast or "water",
        res.contrast_counts,
        pull_res.series_instance_uid,
    )
    return PullResult(
        study_instance_uid=pull_res.study_instance_uid,
        series_instance_uid=pull_res.series_instance_uid,
        dicom_dir=out_dir,
        files=list(res.files),
        series=pull_res.series,
        ephemeral=pull_res.ephemeral,
        extracted_contrast=res.contrast or "water",
        original_file_count=res.total_input_files or len(pull_res.files),
        _cleanup_dir=pull_res._cleanup_dir or Path(pull_res.dicom_dir),
    )


def _extract_dcm_push_info(dcm_paths: Sequence[Path]) -> tuple[list[Path], list[str], list[str]]:
    """Validate DICOM paths exist and collect SOPInstanceUIDs and SeriesDescriptions."""
    paths = [Path(p) for p in dcm_paths]
    if not paths:
        raise PacsError("No DICOM files provided to push_instances().")
    for p in paths:
        if not p.is_file():
            raise PacsError(f"DICOM file to push does not exist: {p}")

    try:
        import pydicom
    except ImportError:
        pydicom = None

    sop_uids: list[str] = []
    series_descs: list[str] = []
    seen_descs: set[str] = set()

    for idx, p in enumerate(paths, start=1):
        sop_uid = ""
        desc = ""
        if pydicom is not None:
            try:
                ds = pydicom.dcmread(str(p), stop_before_pixels=True, force=True)
                sop_uid = str(getattr(ds, "SOPInstanceUID", "") or "").strip()
                desc = str(getattr(ds, "SeriesDescription", "") or "").strip()
            except Exception:
                pass
        if not sop_uid:
            sop_uid = f"{_UID_ROOT}.99.{idx}"
        sop_uids.append(sop_uid)
        if desc and desc not in seen_descs:
            seen_descs.add(desc)
            series_descs.append(desc)

    return paths, sop_uids, series_descs


def _parse_multipart_related(content_type: str, body: bytes) -> list[bytes]:
    """Extract binary payloads from a WADO-RS ``multipart/related`` or single DICOM response."""
    ct_lower = (content_type or "").lower()
    if "multipart/" not in ct_lower:
        return [body] if body else []

    m = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, re.IGNORECASE)
    if not m:
        raise PacsError(f"Missing multipart boundary in Content-Type: {content_type!r}")
    boundary = (m.group(1) or m.group(2)).encode("ascii")
    delimiter = b"--" + boundary

    parts: list[bytes] = []
    chunks = body.split(delimiter)
    for raw in chunks[1:]:
        if raw.startswith(b"--"):
            break
        if raw.startswith(b"\r\n"):
            raw = raw[2:]
        elif raw.startswith(b"\n"):
            raw = raw[1:]
        if not raw:
            continue

        sep_idx = raw.find(b"\r\n\r\n")
        sep_len = 4
        if sep_idx == -1:
            sep_idx = raw.find(b"\n\n")
            sep_len = 2
        if sep_idx == -1:
            continue
        payload = raw[sep_idx + sep_len :]
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        elif payload.endswith(b"\n"):
            payload = payload[:-1]
        if payload:
            parts.append(payload)
    return parts


def _dicom_json_str(item: dict[str, Any], tag: str) -> str:
    entry = item.get(tag)
    if not isinstance(entry, dict):
        return ""
    values = entry.get("Value")
    if not isinstance(values, list) or not values:
        return ""
    first = values[0]
    if isinstance(first, dict):
        for key in ("Alphabetic", "Ideographic", "Phonetic"):
            if first.get(key):
                return str(first[key]).strip()
        return ""
    return str(first).strip()


def _dicom_json_int(item: dict[str, Any], tag: str, default: int = 0) -> int:
    val = _dicom_json_str(item, tag)
    if not val:
        return default
    try:
        return int(float(val))
    except ValueError:
        return default


def _dicom_json_list(item: dict[str, Any], tag: str) -> list[str]:
    entry = item.get(tag)
    if not isinstance(entry, dict):
        return []
    values = entry.get("Value")
    if not isinstance(values, list):
        return []
    out: list[str] = []
    for v in values:
        s = str(v).strip()
        if s:
            out.append(s)
    return out


# ---------------------------------------------------------------------------
# Pure-Python DICOM Upper-Layer C-ECHO (PS3.8) fallback when pynetdicom absent
# ---------------------------------------------------------------------------
def _encode_ae(ae: str) -> bytes:
    clean = (ae or "NPC_SCREEN").encode("ascii", errors="replace")[:16]
    return clean.ljust(16, b" ")


def _tlv_item(item_type: int, payload: bytes) -> bytes:
    return struct.pack(">BBH", item_type, 0, len(payload)) + payload


def _pad_uid_even(uid: str) -> bytes:
    b = uid.encode("ascii")
    if len(b) % 2 == 1:
        b += b"\x00"
    return b


def _elem_implicit_le(group: int, elem: int, data: bytes) -> bytes:
    return struct.pack("<HHI", group, elem, len(data)) + data


def _build_a_associate_rq(called_ae: str, calling_ae: str) -> bytes:
    app_ctx = _tlv_item(0x10, b"1.2.840.10008.3.1.1.1")
    abstract_syntax = _tlv_item(0x30, b"1.2.840.10008.1.1")  # Verification SOP Class
    transfer_syntax = _tlv_item(0x40, b"1.2.840.10008.1.2")  # Implicit VR Little Endian
    pres_ctx_body = struct.pack(">BBBB", 1, 0, 0, 0) + abstract_syntax + transfer_syntax
    pres_ctx = _tlv_item(0x20, pres_ctx_body)

    max_len = _tlv_item(0x51, struct.pack(">I", 16384))
    impl_uid = _tlv_item(0x52, f"{_UID_ROOT}.1".encode("ascii"))
    impl_name = _tlv_item(0x55, b"NPC_SCREEN")
    user_info = _tlv_item(0x50, max_len + impl_uid + impl_name)

    var_items = (
        struct.pack(">HH", 1, 0)
        + _encode_ae(called_ae)
        + _encode_ae(calling_ae)
        + b"\x00" * 32
        + app_ctx
        + pres_ctx
        + user_info
    )
    return struct.pack(">BBI", 0x01, 0, len(var_items)) + var_items


def _build_c_echo_pdata() -> bytes:
    body = (
        _elem_implicit_le(0x0000, 0x0002, _pad_uid_even("1.2.840.10008.1.1"))
        + _elem_implicit_le(0x0000, 0x0100, struct.pack("<H", 0x0030))  # C-ECHO-RQ
        + _elem_implicit_le(0x0000, 0x0110, struct.pack("<H", 1))       # MessageID
        + _elem_implicit_le(0x0000, 0x0800, struct.pack("<H", 0x0101))  # No dataset
    )
    cmd = _elem_implicit_le(0x0000, 0x0000, struct.pack("<I", len(body))) + body
    pdv_data = struct.pack(">BB", 1, 0x03) + cmd
    pdv = struct.pack(">I", len(pdv_data)) + pdv_data
    return struct.pack(">BBI", 0x04, 0, len(pdv)) + pdv


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise EOFError("Unexpected EOF from DICOM peer")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_pdu(sock: socket.socket) -> tuple[int, bytes]:
    header = _recv_exact(sock, 6)
    pdu_type, _reserved, length = struct.unpack(">BBI", header)
    if length > 16 * 1024 * 1024:
        raise ValueError(f"Unreasonable DICOM PDU length: {length}")
    payload = _recv_exact(sock, length) if length else b""
    return pdu_type, payload


def _parse_c_echo_rsp_status(pdata_payload: bytes) -> Optional[int]:
    if len(pdata_payload) < 6:
        return None
    pdv_len = struct.unpack(">I", pdata_payload[:4])[0]
    if pdv_len < 2 or 4 + pdv_len > len(pdata_payload):
        return None
    cmd_bytes = pdata_payload[6 : 4 + pdv_len]
    pos = 0
    while pos + 8 <= len(cmd_bytes):
        grp, elm, val_len = struct.unpack("<HHI", cmd_bytes[pos : pos + 8])
        pos += 8
        if pos + val_len > len(cmd_bytes):
            break
        val = cmd_bytes[pos : pos + val_len]
        pos += val_len
        if grp == 0x0000 and elm == 0x0900 and len(val) >= 2:
            return struct.unpack("<H", val[:2])[0]
    return None


def _pure_python_dicom_echo(
    host: str,
    port: int,
    called_ae: str,
    calling_ae: str,
    timeout_s: float,
) -> tuple[bool, str]:
    """Perform a minimal PS3.8 A-ASSOCIATE + C-ECHO-RQ handshake without pynetdicom."""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s) as sock:
            sock.settimeout(timeout_s)
            sock.sendall(_build_a_associate_rq(called_ae, calling_ae))
            pdu_type, payload = _read_pdu(sock)
            if pdu_type == 0x03:  # A-ASSOCIATE-RJ
                if len(payload) >= 4:
                    _res, result, source, reason = struct.unpack(">BBBB", payload[:4])
                    return False, f"DIMSE association rejected (result={result}, source={source}, reason={reason})"
                return False, "DIMSE association rejected by peer"
            if pdu_type == 0x07:  # A-ABORT
                return False, "DIMSE association aborted by peer"
            if pdu_type != 0x02:  # Not A-ASSOCIATE-AC
                return False, f"Unexpected DICOM PDU type 0x{pdu_type:02x} during association"

            sock.sendall(_build_c_echo_pdata())
            rsp_type, rsp_payload = _read_pdu(sock)
            if rsp_type != 0x04:
                return False, f"Expected P-DATA-TF (0x04) for C-ECHO-RSP, got 0x{rsp_type:02x}"
            status = _parse_c_echo_rsp_status(rsp_payload)
            try:
                sock.sendall(struct.pack(">BBI", 0x05, 0, 4) + b"\x00\x00\x00\x00")
            except OSError:
                pass
            if status == 0x0000:
                return True, f"C-ECHO succeeded via pure-Python UL ({_PYNETDICOM_HINT})"
            if status is None:
                return False, "C-ECHO-RSP missing Status (0000,0900)"
            return False, f"C-ECHO failed with DICOM status 0x{status:04x}"
    except Exception as exc:
        return False, f"DIMSE C-ECHO failed for {host}:{port}: {exc}"


# ---------------------------------------------------------------------------
# Abstract base adapter
# ---------------------------------------------------------------------------
class PacsAdapter(ABC):
    """Abstract base class for PACS transport adapters."""

    def __init__(self, profile: PacsProfile) -> None:
        self.profile = profile

    def _enforce_push_allowed(self, dry_run: bool) -> None:
        if not dry_run and not self.profile.allow_push:
            raise PacsWriteDisabledError(
                f"Write-back disabled for profile {self.profile.name!r} (allow_push=False)."
            )

    @abstractmethod
    def echo(self) -> HealthCheckResult:
        """Check connectivity / health of the PACS endpoint."""

    @abstractmethod
    def find_studies(
        self,
        *,
        patient_id: str = "",
        patient_name: str = "",
        accession_number: str = "",
        study_date: str = "",
        modality: str = "MR",
        body_part_examined: str = "",
        limit: int = 50,
    ) -> list[StudySummary]:
        """Query matching studies."""

    @abstractmethod
    def find_series(self, study_instance_uid: str) -> list[SeriesSummary]:
        """List series in a study and mark T2w-fs candidates."""

    @abstractmethod
    def pull_series(
        self,
        study_instance_uid: str,
        series_instance_uid: str,
        *,
        dest_dir: Optional[Path] = None,
    ) -> PullResult:
        """Retrieve all DICOM instances for a series to a local directory."""

    @abstractmethod
    def push_instances(
        self,
        dcm_paths: Sequence[Path],
        *,
        dry_run: bool = False,
    ) -> PushResult:
        """Push DICOM instances back to PACS (requires ``allow_push=True`` unless ``dry_run=True``)."""


# ---------------------------------------------------------------------------
# DICOMweb + Orthanc REST adapter
# ---------------------------------------------------------------------------
class DicomWebAdapter(PacsAdapter):
    """DICOMweb (QIDO-RS / WADO-RS / STOW-RS) with automatic Orthanc REST fallback."""

    def __init__(self, profile: PacsProfile) -> None:
        super().__init__(profile)
        if not profile.http_url:
            raise PacsError(f"Profile {profile.name!r} requires http_url for {profile.protocol} mode.")
        self.base_url = profile.http_url.rstrip("/")
        prefix = profile.dicomweb_prefix or "/dicom-web"
        if not prefix.startswith("/"):
            prefix = "/" + prefix
        self.dicomweb_url = f"{self.base_url}{prefix.rstrip('/')}"
        self.session = self._build_session()
        self._prefer_orthanc_rest = profile.protocol == "orthanc_rest"

    def _build_session(self) -> requests.Session:
        sess = requests.Session()
        token = self.profile.resolved_bearer_token()
        user = self.profile.resolved_username()
        pwd = self.profile.resolved_password()
        if token:
            sess.headers["Authorization"] = f"Bearer {token}"
        elif user or pwd:
            sess.auth = (user, pwd)
        sess.verify = self.profile.ca_bundle if self.profile.ca_bundle else self.profile.verify_tls
        return sess

    def _request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        kwargs.setdefault("timeout", self.profile.timeout_s)
        try:
            resp = self.session.request(method, url, **kwargs)
        except requests.RequestException as exc:
            raise PacsConnectionError(f"HTTP request to {url} failed: {exc}") from exc

        if resp.status_code in (401, 403):
            raise PacsAuthError(
                f"Authentication failed ({resp.status_code}) for profile {self.profile.name!r} at {url}"
            )
        return resp

    @staticmethod
    def _raise_for_unexpected_status(resp: requests.Response, context: str) -> None:
        if resp.status_code >= 400:
            snippet = (resp.text or "").strip().splitlines()[0][:200] if resp.text else ""
            raise PacsError(f"{context} failed with HTTP {resp.status_code}: {snippet}")

    def echo(self) -> HealthCheckResult:
        t0 = time.perf_counter()
        try:
            if not self._prefer_orthanc_rest:
                resp = self._request(
                    "GET",
                    f"{self.dicomweb_url}/studies",
                    params={"limit": 1},
                    headers={"Accept": "application/dicom+json"},
                )
                if resp.status_code != 404:
                    self._raise_for_unexpected_status(resp, "QIDO-RS echo")
                    latency = (time.perf_counter() - t0) * 1000.0
                    return HealthCheckResult(
                        ok=True,
                        profile=self.profile.name,
                        protocol="dicomweb",
                        latency_ms=round(latency, 2),
                        message=f"DICOMweb reachable ({resp.status_code})",
                        server_info={"url": self.dicomweb_url, "status_code": resp.status_code},
                    )
                self._prefer_orthanc_rest = True

            resp = self._request("GET", f"{self.base_url}/system")
            self._raise_for_unexpected_status(resp, "Orthanc REST /system")
            info = resp.json() if resp.content else {}
            latency = (time.perf_counter() - t0) * 1000.0
            version = info.get("Version", "unknown") if isinstance(info, dict) else "unknown"
            return HealthCheckResult(
                ok=True,
                profile=self.profile.name,
                protocol="orthanc_rest",
                latency_ms=round(latency, 2),
                message=f"Orthanc REST reachable (v{version})",
                server_info=info if isinstance(info, dict) else {"raw": str(info)},
            )
        except (PacsAuthError, PacsConnectionError, PacsError) as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            return HealthCheckResult(
                ok=False,
                profile=self.profile.name,
                protocol=self.profile.protocol,
                latency_ms=round(latency, 2),
                message=str(exc),
                server_info={"error_type": type(exc).__name__},
            )

    def find_studies(
        self,
        *,
        patient_id: str = "",
        patient_name: str = "",
        accession_number: str = "",
        study_date: str = "",
        modality: str = "MR",
        body_part_examined: str = "",
        limit: int = 50,
    ) -> list[StudySummary]:
        if not self._prefer_orthanc_rest:
            params: dict[str, Any] = {
                "limit": int(limit),
                "includefield": "00080020,00080050,00080061,00081030,00100010,00100020,00180015,0020000D,00201206",
            }
            if patient_id:
                params["PatientID"] = patient_id
            if patient_name:
                params["PatientName"] = patient_name
            if accession_number:
                params["AccessionNumber"] = accession_number
            if study_date:
                params["StudyDate"] = study_date
            if modality:
                params["ModalitiesInStudy"] = modality
            if body_part_examined:
                params["BodyPartExamined"] = body_part_examined

            resp = self._request(
                "GET",
                f"{self.dicomweb_url}/studies",
                params=params,
                headers={"Accept": "application/dicom+json"},
            )
            if resp.status_code == 204 or (resp.status_code == 200 and not resp.content.strip()):
                return []
            if resp.status_code != 404:
                self._raise_for_unexpected_status(resp, "QIDO-RS find_studies")
                items = resp.json() or []
                out: list[StudySummary] = []
                for item in items[:limit]:
                    uid = _dicom_json_str(item, "0020000D")
                    if not uid:
                        continue
                    out.append(
                        StudySummary(
                            study_instance_uid=uid,
                            patient_id=_dicom_json_str(item, "00100020"),
                            patient_name=_dicom_json_str(item, "00100010"),
                            accession_number=_dicom_json_str(item, "00080050"),
                            study_date=_dicom_json_str(item, "00080020"),
                            study_description=_dicom_json_str(item, "00081030"),
                            modalities=_dicom_json_list(item, "00080061"),
                            num_series=_dicom_json_int(item, "00201206", 0),
                            body_part_examined=_dicom_json_str(item, "00180015"),
                        )
                    )
                _logger.info("QIDO-RS find_studies returned %d study(ies)", len(out))
                return out
            self._prefer_orthanc_rest = True

        # Orthanc native REST fallback
        query: dict[str, str] = {}
        if patient_id:
            query["PatientID"] = patient_id
        if patient_name:
            query["PatientName"] = patient_name
        if accession_number:
            query["AccessionNumber"] = accession_number
        if study_date:
            query["StudyDate"] = study_date
        if modality:
            query["ModalitiesInStudy"] = modality
        if body_part_examined:
            query["BodyPartExamined"] = body_part_examined

        resp = self._request(
            "POST",
            f"{self.base_url}/tools/find",
            json={"Level": "Study", "Query": query, "Expand": True, "Limit": int(limit)},
        )
        self._raise_for_unexpected_status(resp, "Orthanc /tools/find studies")
        raw_studies = resp.json() or []
        results: list[StudySummary] = []
        for st in raw_studies[:limit]:
            main = st.get("MainDicomTags") or {}
            pt = st.get("PatientMainDicomTags") or {}
            uid = str(main.get("StudyInstanceUID") or "").strip()
            if not uid:
                continue
            mods_raw = main.get("ModalitiesInStudy") or ""
            mods = [m.strip() for m in str(mods_raw).split("\\") if m.strip()] if mods_raw else []
            series_list = st.get("Series") or []
            results.append(
                StudySummary(
                    study_instance_uid=uid,
                    patient_id=str(pt.get("PatientID") or "").strip(),
                    patient_name=str(pt.get("PatientName") or "").strip(),
                    accession_number=str(main.get("AccessionNumber") or "").strip(),
                    study_date=str(main.get("StudyDate") or "").strip(),
                    study_description=str(main.get("StudyDescription") or "").strip(),
                    modalities=mods,
                    num_series=len(series_list) if isinstance(series_list, list) else 0,
                    body_part_examined=str(main.get("BodyPartExamined") or "").strip(),
                    orthanc_id=st.get("ID"),
                )
            )
        _logger.info("Orthanc REST find_studies returned %d study(ies)", len(results))
        return results

    def find_series(self, study_instance_uid: str) -> list[SeriesSummary]:
        if not study_instance_uid:
            raise PacsError("study_instance_uid is required")

        if not self._prefer_orthanc_rest:
            resp = self._request(
                "GET",
                f"{self.dicomweb_url}/studies/{quote(study_instance_uid, safe='')}/series",
                params={"includefield": "00080060,0008103E,00180015,00181030,0020000E,00200011,00201209"},
                headers={"Accept": "application/dicom+json"},
            )
            if resp.status_code == 204 or (resp.status_code == 200 and not resp.content.strip()):
                return []
            if resp.status_code != 404:
                self._raise_for_unexpected_status(resp, "QIDO-RS find_series")
                items = resp.json() or []
                out: list[SeriesSummary] = []
                for item in items:
                    suid = _dicom_json_str(item, "0020000E")
                    if not suid:
                        continue
                    desc = _dicom_json_str(item, "0008103E")
                    proto = _dicom_json_str(item, "00181030")
                    out.append(
                        SeriesSummary(
                            study_instance_uid=study_instance_uid,
                            series_instance_uid=suid,
                            series_number=_dicom_json_str(item, "00200011"),
                            series_description=desc,
                            protocol_name=proto,
                            modality=_dicom_json_str(item, "00080060"),
                            num_instances=_dicom_json_int(item, "00201209", 0),
                            is_t2w_fs=_is_t2w_fs_series(desc, proto),
                            body_part_examined=_dicom_json_str(item, "00180015"),
                        )
                    )
                return _score_and_sort_series(out)
            self._prefer_orthanc_rest = True

        resp = self._request(
            "POST",
            f"{self.base_url}/tools/find",
            json={
                "Level": "Series",
                "Query": {"StudyInstanceUID": study_instance_uid},
                "Expand": True,
            },
        )
        self._raise_for_unexpected_status(resp, "Orthanc /tools/find series")
        raw_series = resp.json() or []
        results: list[SeriesSummary] = []
        for sr in raw_series:
            main = sr.get("MainDicomTags") or {}
            suid = str(main.get("SeriesInstanceUID") or "").strip()
            if not suid:
                continue
            desc = str(main.get("SeriesDescription") or "").strip()
            proto = str(main.get("ProtocolName") or "").strip()
            instances = sr.get("Instances") or []
            results.append(
                SeriesSummary(
                    study_instance_uid=study_instance_uid,
                    series_instance_uid=suid,
                    series_number=str(main.get("SeriesNumber") or "").strip(),
                    series_description=desc,
                    protocol_name=proto,
                    modality=str(main.get("Modality") or "").strip(),
                    num_instances=len(instances) if isinstance(instances, list) else 0,
                    is_t2w_fs=_is_t2w_fs_series(desc, proto),
                    body_part_examined=str(main.get("BodyPartExamined") or "").strip(),
                    orthanc_id=sr.get("ID"),
                )
            )
        extra_tags_by_uid: dict[str, Mapping[str, Any]] = {}
        fetched = 0
        for sr in results:
            if fetched >= _MAX_ORTHANC_SHARED_TAGS_SERIES:
                break
            if not sr.orthanc_id or sr.modality.upper() not in ("", "MR"):
                continue
            shared = self._fetch_orthanc_shared_tags(sr.orthanc_id)
            fetched += 1
            if shared:
                extra_tags_by_uid[sr.series_instance_uid] = shared
        return _score_and_sort_series(results, extra_tags_by_uid=extra_tags_by_uid)

    def _fetch_orthanc_shared_tags(self, orthanc_id: str) -> dict[str, Any]:
        """Fetch lightweight Tier-2 series tags from Orthanc REST; degrade to Tier-1 on any error."""
        try:
            resp = self._request(
                "GET",
                f"{self.base_url}/series/{quote(str(orthanc_id), safe='')}/shared-tags?simplify",
                timeout=min(float(self.profile.timeout_s), 5.0),
            )
            if resp.status_code != 200:
                return {}
            data = resp.json()
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            _logger.debug(
                "Orthanc /shared-tags unavailable for series %s (%s); using Tier-1 tags.",
                orthanc_id,
                exc,
            )
            return {}

    def _resolve_orthanc_series_id(
        self, study_instance_uid: str, series_instance_uid: str
    ) -> tuple[str, Optional[SeriesSummary]]:
        series_list = self.find_series(study_instance_uid)
        for s in series_list:
            if s.series_instance_uid == series_instance_uid and s.orthanc_id:
                return s.orthanc_id, s

        resp = self._request("POST", f"{self.base_url}/tools/lookup", data=series_instance_uid)
        self._raise_for_unexpected_status(resp, "Orthanc /tools/lookup")
        entries = resp.json() or []
        for entry in entries:
            if entry.get("Type") == "Series" and entry.get("ID"):
                return str(entry["ID"]), None
        raise PacsError(f"Series {series_instance_uid} not found on Orthanc server")

    def pull_series(
        self,
        study_instance_uid: str,
        series_instance_uid: str,
        *,
        dest_dir: Optional[Path] = None,
    ) -> PullResult:
        pull_dir, ephemeral = _make_pull_dir(dest_dir)
        files: list[Path] = []
        matched_series: Optional[SeriesSummary] = None
        try:
            if not self._prefer_orthanc_rest:
                url = (
                    f"{self.dicomweb_url}/studies/{quote(study_instance_uid, safe='')}"
                    f"/series/{quote(series_instance_uid, safe='')}"
                )
                resp = self._request(
                    "GET",
                    url,
                    headers={"Accept": 'multipart/related; type="application/dicom"'},
                )
                if resp.status_code != 404:
                    self._raise_for_unexpected_status(resp, "WADO-RS pull_series")
                    parts = _parse_multipart_related(resp.headers.get("Content-Type", ""), resp.content)
                    if not parts:
                        raise PacsError(f"WADO-RS returned 0 instances for series {series_instance_uid}")
                    for idx, payload in enumerate(parts, start=1):
                        out_file = pull_dir / f"im_{idx:05d}.dcm"
                        out_file.write_bytes(payload)
                        files.append(out_file)
                    return _maybe_extract_dixon_water(
                        PullResult(
                            study_instance_uid=study_instance_uid,
                            series_instance_uid=series_instance_uid,
                            dicom_dir=pull_dir,
                            files=files,
                            series=matched_series,
                            ephemeral=ephemeral,
                        )
                    )
                self._prefer_orthanc_rest = True

            orthanc_series_id, matched_series = self._resolve_orthanc_series_id(
                study_instance_uid, series_instance_uid
            )
            resp = self._request("GET", f"{self.base_url}/series/{orthanc_series_id}/archive")
            self._raise_for_unexpected_status(resp, "Orthanc series archive pull")

            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                root_resolved = pull_dir.resolve()
                idx = 0
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    rel = Path(info.filename)
                    if rel.is_absolute() or ".." in rel.parts:
                        raise PacsError(f"Unsafe archive entry path: {info.filename!r}")
                    idx += 1
                    target = (pull_dir / f"im_{idx:05d}.dcm").resolve()
                    if target.parent != root_resolved:
                        raise PacsError(f"Unsafe archive destination: {target}")
                    target.write_bytes(zf.read(info.filename))
                    files.append(target)

            if not files:
                raise PacsError(f"Orthanc archive contained 0 DICOM files for series {series_instance_uid}")

            return _maybe_extract_dixon_water(
                PullResult(
                    study_instance_uid=study_instance_uid,
                    series_instance_uid=series_instance_uid,
                    dicom_dir=pull_dir,
                    files=files,
                    series=matched_series,
                    ephemeral=ephemeral,
                )
            )
        except Exception:
            if ephemeral:
                shutil.rmtree(pull_dir, ignore_errors=True)
            raise

    def push_instances(
        self,
        dcm_paths: Sequence[Path],
        *,
        dry_run: bool = False,
    ) -> PushResult:
        self._enforce_push_allowed(dry_run)
        paths, sop_uids, series_descs = _extract_dcm_push_info(dcm_paths)
        if dry_run:
            return PushResult(
                ok=True,
                pushed_count=len(paths),
                sop_instance_uids=sop_uids,
                series_descriptions=series_descs,
                message=f"Dry-run validated {len(paths)} DICOM instance(s) for profile {self.profile.name!r}.",
                dry_run=True,
            )

        if not self._prefer_orthanc_rest:
            boundary = f"npc_stow_{uuid.uuid4().hex}"
            chunks: list[bytes] = []
            for p in paths:
                chunks.append(
                    f"--{boundary}\r\nContent-Type: application/dicom\r\n\r\n".encode("ascii")
                    + p.read_bytes()
                    + b"\r\n"
                )
            chunks.append(f"--{boundary}--\r\n".encode("ascii"))
            body = b"".join(chunks)

            resp = self._request(
                "POST",
                f"{self.dicomweb_url}/studies",
                data=body,
                headers={
                    "Content-Type": f'multipart/related; type="application/dicom"; boundary={boundary}',
                    "Accept": "application/dicom+json",
                },
            )
            if resp.status_code != 404:
                self._raise_for_unexpected_status(resp, "STOW-RS push_instances")
                return PushResult(
                    ok=True,
                    pushed_count=len(paths),
                    sop_instance_uids=sop_uids,
                    series_descriptions=series_descs,
                    message=f"Pushed {len(paths)} instance(s) via STOW-RS.",
                    dry_run=False,
                )
            self._prefer_orthanc_rest = True

        pushed = 0
        for p in paths:
            resp = self._request(
                "POST",
                f"{self.base_url}/instances",
                data=p.read_bytes(),
                headers={"Content-Type": "application/dicom"},
            )
            self._raise_for_unexpected_status(resp, f"Orthanc POST /instances ({p.name})")
            pushed += 1

        return PushResult(
            ok=True,
            pushed_count=pushed,
            sop_instance_uids=sop_uids,
            series_descriptions=series_descs,
            message=f"Pushed {pushed} instance(s) via Orthanc REST /instances.",
            dry_run=False,
        )


# ---------------------------------------------------------------------------
# DIMSE adapter (pynetdicom + pure-Python C-ECHO fallback)
# ---------------------------------------------------------------------------
def _load_pynetdicom() -> Optional[dict[str, Any]]:
    try:
        from pynetdicom import (
            AE,
            ALL_TRANSFER_SYNTAXES,
            StoragePresentationContexts,
            VerificationPresentationContexts,
            build_role,
            evt,
        )
        from pynetdicom.sop_class import (
            StudyRootQueryRetrieveInformationModelFind,
            StudyRootQueryRetrieveInformationModelGet,
            StudyRootQueryRetrieveInformationModelMove,
        )

        return {
            "AE": AE,
            "ALL_TRANSFER_SYNTAXES": ALL_TRANSFER_SYNTAXES,
            "StoragePresentationContexts": StoragePresentationContexts,
            "VerificationPresentationContexts": VerificationPresentationContexts,
            "build_role": build_role,
            "evt": evt,
            "StudyRootFind": StudyRootQueryRetrieveInformationModelFind,
            "StudyRootGet": StudyRootQueryRetrieveInformationModelGet,
            "StudyRootMove": StudyRootQueryRetrieveInformationModelMove,
        }
    except ImportError:
        return None


class DimseAdapter(PacsAdapter):
    """DIMSE adapter using ``pynetdicom`` (with pure-Python UL C-ECHO fallback)."""

    def _require_pynetdicom(self) -> dict[str, Any]:
        pn = _load_pynetdicom()
        if pn is None:
            raise PacsConnectionError(_PYNETDICOM_HINT)
        return pn

    def echo(self) -> HealthCheckResult:
        t0 = time.perf_counter()
        pn = _load_pynetdicom()
        if pn is None:
            ok, msg = _pure_python_dicom_echo(
                self.profile.host,
                self.profile.dimse_port,
                self.profile.ae_title,
                self.profile.calling_ae_title,
                self.profile.timeout_s,
            )
            latency = (time.perf_counter() - t0) * 1000.0
            return HealthCheckResult(
                ok=ok,
                profile=self.profile.name,
                protocol="dimse",
                latency_ms=round(latency, 2),
                message=msg,
                server_info={"transport": "pure_python_ul", "pynetdicom": False},
            )

        ae = pn["AE"](ae_title=self.profile.calling_ae_title)
        ae.acse_timeout = self.profile.timeout_s
        ae.dimse_timeout = self.profile.timeout_s
        ae.network_timeout = self.profile.timeout_s
        ae.requested_contexts = pn["VerificationPresentationContexts"]
        assoc = ae.associate(self.profile.host, self.profile.dimse_port, ae_title=self.profile.ae_title)
        latency = (time.perf_counter() - t0) * 1000.0
        if not assoc.is_established:
            return HealthCheckResult(
                ok=False,
                profile=self.profile.name,
                protocol="dimse",
                latency_ms=round(latency, 2),
                message=f"DIMSE association failed to {self.profile.host}:{self.profile.dimse_port} ({self.profile.ae_title})",
                server_info={"pynetdicom": True},
            )
        try:
            status = assoc.send_c_echo()
            ok = bool(status is not None and getattr(status, "Status", None) == 0x0000)
            return HealthCheckResult(
                ok=ok,
                profile=self.profile.name,
                protocol="dimse",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                message="DIMSE C-ECHO succeeded" if ok else f"DIMSE C-ECHO status={getattr(status, 'Status', None)}",
                server_info={"pynetdicom": True, "ae_title": self.profile.ae_title},
            )
        finally:
            assoc.release()

    def find_studies(
        self,
        *,
        patient_id: str = "",
        patient_name: str = "",
        accession_number: str = "",
        study_date: str = "",
        modality: str = "MR",
        body_part_examined: str = "",
        limit: int = 50,
    ) -> list[StudySummary]:
        import warnings

        pn = self._require_pynetdicom()
        from pydicom.dataset import Dataset

        # BodyPartExamined (0018,0015) is a DICOM SERIES-level attribute: when filtering by
        # scan position, run a SERIES-level C-FIND and group distinct studies so PACS servers
        # like Orthanc return matches rapidly even when BodyPartExamined is not on STUDY level.
        use_series_level = bool(body_part_examined.strip())
        ds = Dataset()
        if use_series_level:
            bp_query = body_part_examined.strip()
            if "*" not in bp_query and "?" not in bp_query:
                bp_query = f"*{bp_query.upper()}*"
            ds.QueryRetrieveLevel = "SERIES"
            ds.StudyInstanceUID = ""
            ds.SeriesInstanceUID = ""
            ds.PatientID = patient_id or ""
            ds.PatientName = patient_name or ""
            if accession_number:
                ds.AccessionNumber = accession_number
            ds.StudyDate = study_date or ""
            if modality:
                ds.Modality = modality
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                ds.BodyPartExamined = bp_query
        else:
            ds.QueryRetrieveLevel = "STUDY"
            ds.PatientID = patient_id or ""
            ds.PatientName = patient_name or ""
            if accession_number:
                ds.AccessionNumber = accession_number
            ds.StudyDate = study_date or ""
            if modality:
                ds.ModalitiesInStudy = modality
            ds.BodyPartExamined = ""
            ds.StudyInstanceUID = ""

        ae = pn["AE"](ae_title=self.profile.calling_ae_title)
        ae.acse_timeout = self.profile.timeout_s
        ae.dimse_timeout = self.profile.timeout_s
        ae.network_timeout = self.profile.timeout_s
        ae.add_requested_context(pn["StudyRootFind"])

        assoc = ae.associate(self.profile.host, self.profile.dimse_port, ae_title=self.profile.ae_title)
        if not assoc.is_established:
            raise PacsConnectionError(
                f"DIMSE C-FIND association failed to {self.profile.host}:{self.profile.dimse_port}"
            )

        out: list[StudySummary] = []
        by_uid: dict[str, StudySummary] = {}
        stopped_early = False
        try:
            for status, ident in assoc.send_c_find(ds, pn["StudyRootFind"]):
                if status is None:
                    raise PacsConnectionError("DIMSE C-FIND timed out or lost connection")
                status_code = getattr(status, "Status", None)
                if status_code in (0xFF00, 0xFF01) and ident is not None:
                    uid = str(getattr(ident, "StudyInstanceUID", "") or "").strip()
                    if not uid:
                        continue
                    bp_val = str(getattr(ident, "BodyPartExamined", "") or "").strip()
                    if use_series_level:
                        mod_one = str(getattr(ident, "Modality", "") or "").strip()
                        existing = by_uid.get(uid)
                        if existing is not None:
                            existing.num_series += 1
                            if mod_one and mod_one not in existing.modalities:
                                existing.modalities.append(mod_one)
                            if bp_val and not existing.body_part_examined:
                                existing.body_part_examined = bp_val
                            continue
                        st_item = StudySummary(
                            study_instance_uid=uid,
                            patient_id=str(getattr(ident, "PatientID", "") or "").strip(),
                            patient_name=str(getattr(ident, "PatientName", "") or "").strip(),
                            accession_number=str(getattr(ident, "AccessionNumber", "") or "").strip(),
                            study_date=str(getattr(ident, "StudyDate", "") or "").strip(),
                            study_description=str(getattr(ident, "StudyDescription", "") or "").strip(),
                            modalities=[mod_one] if mod_one else [],
                            num_series=1,
                            body_part_examined=bp_val,
                        )
                        by_uid[uid] = st_item
                        out.append(st_item)
                        if len(out) >= limit:
                            stopped_early = True
                            break
                        continue

                    mods_val = getattr(ident, "ModalitiesInStudy", "")
                    if isinstance(mods_val, (list, tuple)):
                        mods = [str(m).strip() for m in mods_val if str(m).strip()]
                    else:
                        mods = [m.strip() for m in str(mods_val).split("\\") if m.strip()] if mods_val else []
                    try:
                        n_series = int(getattr(ident, "NumberOfStudyRelatedSeries", 0) or 0)
                    except (TypeError, ValueError):
                        n_series = 0
                    out.append(
                        StudySummary(
                            study_instance_uid=uid,
                            patient_id=str(getattr(ident, "PatientID", "") or "").strip(),
                            patient_name=str(getattr(ident, "PatientName", "") or "").strip(),
                            accession_number=str(getattr(ident, "AccessionNumber", "") or "").strip(),
                            study_date=str(getattr(ident, "StudyDate", "") or "").strip(),
                            study_description=str(getattr(ident, "StudyDescription", "") or "").strip(),
                            modalities=mods,
                            num_series=n_series,
                            body_part_examined=bp_val,
                        )
                    )
                    if len(out) >= limit:
                        stopped_early = True
                        break
        finally:
            if stopped_early:
                assoc.abort()
            else:
                assoc.release()
        return out

    def find_series(self, study_instance_uid: str) -> list[SeriesSummary]:
        pn = self._require_pynetdicom()
        from pydicom.dataset import Dataset

        ds = Dataset()
        ds.QueryRetrieveLevel = "SERIES"
        ds.StudyInstanceUID = study_instance_uid
        ds.SeriesInstanceUID = ""
        ds.SeriesNumber = ""
        ds.SeriesDescription = ""
        ds.ProtocolName = ""
        ds.Modality = ""
        ds.BodyPartExamined = ""
        ds.NumberOfSeriesRelatedInstances = ""

        ae = pn["AE"](ae_title=self.profile.calling_ae_title)
        ae.acse_timeout = self.profile.timeout_s
        ae.dimse_timeout = self.profile.timeout_s
        ae.network_timeout = self.profile.timeout_s
        ae.add_requested_context(pn["StudyRootFind"])

        assoc = ae.associate(self.profile.host, self.profile.dimse_port, ae_title=self.profile.ae_title)
        if not assoc.is_established:
            raise PacsConnectionError(
                f"DIMSE C-FIND association failed to {self.profile.host}:{self.profile.dimse_port}"
            )

        out: list[SeriesSummary] = []
        try:
            for status, ident in assoc.send_c_find(ds, pn["StudyRootFind"]):
                if status is None:
                    raise PacsConnectionError("DIMSE C-FIND series timed out")
                status_code = getattr(status, "Status", None)
                if status_code in (0xFF00, 0xFF01) and ident is not None:
                    suid = str(getattr(ident, "SeriesInstanceUID", "") or "").strip()
                    if not suid:
                        continue
                    desc = str(getattr(ident, "SeriesDescription", "") or "").strip()
                    proto = str(getattr(ident, "ProtocolName", "") or "").strip()
                    try:
                        n_inst = int(getattr(ident, "NumberOfSeriesRelatedInstances", 0) or 0)
                    except (TypeError, ValueError):
                        n_inst = 0
                    out.append(
                        SeriesSummary(
                            study_instance_uid=study_instance_uid,
                            series_instance_uid=suid,
                            series_number=str(getattr(ident, "SeriesNumber", "") or "").strip(),
                            series_description=desc,
                            protocol_name=proto,
                            modality=str(getattr(ident, "Modality", "") or "").strip(),
                            num_instances=n_inst,
                            is_t2w_fs=_is_t2w_fs_series(desc, proto),
                            body_part_examined=str(getattr(ident, "BodyPartExamined", "") or "").strip(),
                        )
                    )
        finally:
            assoc.release()
        return _score_and_sort_series(out)

    def _discover_series_sop_classes(
        self, study_instance_uid: str, series_instance_uid: str
    ) -> list[str]:
        """Query IMAGE-level C-FIND to discover the exact SOPClassUIDs inside a series."""
        pn = self._require_pynetdicom()
        from pydicom.dataset import Dataset

        ds = Dataset()
        ds.QueryRetrieveLevel = "IMAGE"
        ds.StudyInstanceUID = study_instance_uid
        ds.SeriesInstanceUID = series_instance_uid
        ds.SOPInstanceUID = ""
        ds.SOPClassUID = ""

        ae = pn["AE"](ae_title=self.profile.calling_ae_title)
        ae.acse_timeout = self.profile.timeout_s
        ae.dimse_timeout = self.profile.timeout_s
        ae.network_timeout = self.profile.timeout_s
        ae.add_requested_context(pn["StudyRootFind"])

        assoc = ae.associate(self.profile.host, self.profile.dimse_port, ae_title=self.profile.ae_title)
        if not assoc.is_established:
            return []

        sops: list[str] = []
        seen: set[str] = set()
        try:
            for status, ident in assoc.send_c_find(ds, pn["StudyRootFind"]):
                if status is None:
                    break
                status_code = getattr(status, "Status", None)
                if status_code in (0xFF00, 0xFF01) and ident is not None:
                    sop = str(getattr(ident, "SOPClassUID", "") or "").strip()
                    if sop and sop not in seen:
                        seen.add(sop)
                        sops.append(sop)
        except Exception:
            return sops
        finally:
            assoc.release()
        return sops

    def pull_series(
        self,
        study_instance_uid: str,
        series_instance_uid: str,
        *,
        dest_dir: Optional[Path] = None,
    ) -> PullResult:
        pn = self._require_pynetdicom()
        from pydicom.dataset import Dataset

        pull_dir, ephemeral = _make_pull_dir(dest_dir)
        files: list[Path] = []
        counter = [0]

        def _handle_store(event: Any) -> int:
            ds = event.dataset
            ds.file_meta = event.file_meta
            counter[0] += 1
            out_file = pull_dir / f"im_{counter[0]:05d}.dcm"
            try:
                ds.save_as(str(out_file), enforce_file_format=True)
            except TypeError:
                ds.save_as(str(out_file), write_like_original=False)
            files.append(out_file)
            return 0x0000

        ds_req = Dataset()
        ds_req.QueryRetrieveLevel = "SERIES"
        ds_req.StudyInstanceUID = study_instance_uid
        ds_req.SeriesInstanceUID = series_instance_uid

        ae = pn["AE"](ae_title=self.profile.calling_ae_title)
        ae.acse_timeout = self.profile.timeout_s
        ae.dimse_timeout = self.profile.timeout_s
        ae.network_timeout = self.profile.timeout_s
        handlers = [(pn["evt"].EVT_C_STORE, _handle_store)]

        try:
            if self.profile.retrieve_method == "c-move":
                ae.supported_contexts = pn["StoragePresentationContexts"]
                ae.add_requested_context(pn["StudyRootMove"])
                scp = ae.start_server(("0.0.0.0", self.profile.c_move_port), block=False, evt_handlers=handlers)
                try:
                    assoc = ae.associate(
                        self.profile.host, self.profile.dimse_port, ae_title=self.profile.ae_title
                    )
                    if not assoc.is_established:
                        raise PacsConnectionError("DIMSE C-MOVE association failed")
                    try:
                        for status, _ident in assoc.send_c_move(
                            ds_req, self.profile.calling_ae_title, pn["StudyRootMove"]
                        ):
                            if status is None:
                                raise PacsConnectionError("DIMSE C-MOVE timed out")
                    finally:
                        assoc.release()
                finally:
                    scp.shutdown()
            else:
                from pydicom.uid import (
                    DeflatedExplicitVRLittleEndian,
                    ExplicitVRBigEndian,
                    ExplicitVRLittleEndian,
                    ImplicitVRLittleEndian,
                    JPEGBaseline8Bit,
                    JPEGLSLossless,
                    JPEGLosslessSV1,
                    JPEG2000,
                    JPEG2000Lossless,
                    RLELossless,
                )

                build_role_fn = pn.get("build_role")
                if build_role_fn is None:
                    from pynetdicom import build_role as build_role_fn

                all_ts = [
                    ExplicitVRLittleEndian,
                    ImplicitVRLittleEndian,
                    ExplicitVRBigEndian,
                    DeflatedExplicitVRLittleEndian,
                    JPEGLosslessSV1,
                    JPEG2000Lossless,
                    JPEG2000,
                    JPEGLSLossless,
                    JPEGBaseline8Bit,
                    RLELossless,
                ]
                uncompressed_ts = all_ts[:4]
                core_ts = all_ts[:2]

                # Stay well within the DICOM 128 presentation-context limit (73 total)
                # while covering MR/CT image SOPs plus common vendor companion objects
                # (e.g. Philips RawDataStorage ExamCard bundled inside MR series).
                default_sop_ts: list[tuple[str, list[Any]]] = [
                    ("1.2.840.10008.5.1.4.1.1.4", all_ts),       # MR Image Storage
                    ("1.2.840.10008.5.1.4.1.1.4.1", all_ts),     # Enhanced MR Image Storage
                    ("1.2.840.10008.5.1.4.1.1.4.4", all_ts),     # Legacy Converted Enhanced MR
                    ("1.2.840.10008.5.1.4.1.1.2", all_ts),       # CT Image Storage
                    ("1.2.840.10008.5.1.4.1.1.7", all_ts),       # Secondary Capture Image Storage
                    ("1.2.840.10008.5.1.4.1.1.66", uncompressed_ts),     # Raw Data Storage (e.g. Philips ExamCard)
                    ("1.2.840.10008.5.1.4.1.1.66.4", uncompressed_ts),   # Segmentation Storage
                    ("1.2.840.10008.5.1.4.1.1.104.1", uncompressed_ts),  # Encapsulated PDF Storage
                    ("1.2.840.10008.5.1.4.1.1.4.2", core_ts),    # MR Spectroscopy Storage
                    ("1.2.840.10008.5.1.4.1.1.11.1", core_ts),   # Grayscale Softcopy Presentation State
                    ("1.2.840.10008.5.1.4.1.1.88.11", core_ts),  # Basic Text SR Storage
                    ("1.2.840.10008.5.1.4.1.1.88.22", core_ts),  # Enhanced SR Storage
                    ("1.2.840.10008.5.1.4.1.1.88.33", core_ts),  # Comprehensive SR Storage
                ]

                def _run_cget_attempt(sop_ts_pairs: Sequence[tuple[str, Sequence[Any]]]) -> tuple[int, Optional[int]]:
                    attempt_ae = pn["AE"](ae_title=self.profile.calling_ae_title)
                    attempt_ae.acse_timeout = self.profile.timeout_s
                    attempt_ae.dimse_timeout = self.profile.timeout_s
                    attempt_ae.network_timeout = self.profile.timeout_s
                    attempt_ae.add_requested_context(pn["StudyRootGet"])
                    ext_neg = []
                    for sop_uid, tss in sop_ts_pairs:
                        for ts in tss:
                            attempt_ae.add_requested_context(sop_uid, [ts])
                        ext_neg.append(build_role_fn(sop_uid, scp_role=True))
                    assoc = attempt_ae.associate(
                        self.profile.host,
                        self.profile.dimse_port,
                        ae_title=self.profile.ae_title,
                        ext_neg=ext_neg,
                        evt_handlers=handlers,
                    )
                    if not assoc.is_established:
                        raise PacsConnectionError("DIMSE C-GET association failed")
                    failed = 0
                    final_status: Optional[int] = None
                    try:
                        for status, _ident in assoc.send_c_get(ds_req, pn["StudyRootGet"]):
                            if status is None:
                                raise PacsConnectionError("DIMSE C-GET timed out")
                            st_code = getattr(status, "Status", None)
                            if st_code is not None:
                                final_status = int(st_code)
                            failed = max(
                                failed,
                                int(getattr(status, "NumberOfFailedSuboperations", 0) or 0),
                            )
                    finally:
                        assoc.release()
                    return failed, final_status

                failed_subops, last_status = _run_cget_attempt(default_sop_ts)
                discovered_sops: list[str] = []

                # If the peer failed any sub-operations (e.g. a vendor-private SOP class or
                # unexpected compressed transfer syntax on a companion object), discover the
                # exact SOPClassUIDs in this series via IMAGE-level C-FIND and retry once.
                if failed_subops > 0 or (last_status is not None and last_status >= 0xC000):
                    discovered_sops = self._discover_series_sop_classes(
                        study_instance_uid, series_instance_uid
                    )
                    if discovered_sops:
                        for partial in files:
                            try:
                                partial.unlink(missing_ok=True)
                            except OSError:
                                pass
                        files.clear()
                        counter[0] = 0
                        ts_budget = max(1, min(len(all_ts), 127 // len(discovered_sops)))
                        retry_ts = all_ts[:ts_budget]
                        retry_pairs = [(sop_uid, retry_ts) for sop_uid in discovered_sops]
                        failed_subops, last_status = _run_cget_attempt(retry_pairs)

                peer_aborted = last_status is not None and last_status >= 0xC000
                if peer_aborted or (failed_subops > 0 and len(files) <= 1):
                    sop_hint = f"; series SOPClassUIDs={discovered_sops}" if discovered_sops else ""
                    status_hint = f", status=0x{last_status:04x}" if last_status is not None else ""
                    raise PacsError(
                        f"DIMSE C-GET failed on peer ({failed_subops} failed sub-operation(s), "
                        f"{len(files)} file(s) received{status_hint}) for series {series_instance_uid}{sop_hint}"
                    )
                if failed_subops > 0:
                    _logger.warning(
                        "DIMSE C-GET completed with %d failed sub-operation(s) and %d file(s) received for series %s",
                        failed_subops,
                        len(files),
                        series_instance_uid,
                    )

            if not files:
                raise PacsError(f"DIMSE retrieve returned 0 instances for series {series_instance_uid}")

            return _maybe_extract_dixon_water(
                PullResult(
                    study_instance_uid=study_instance_uid,
                    series_instance_uid=series_instance_uid,
                    dicom_dir=pull_dir,
                    files=files,
                    series=None,
                    ephemeral=ephemeral,
                )
            )
        except Exception:
            if ephemeral:
                shutil.rmtree(pull_dir, ignore_errors=True)
            raise

    def push_instances(
        self,
        dcm_paths: Sequence[Path],
        *,
        dry_run: bool = False,
    ) -> PushResult:
        self._enforce_push_allowed(dry_run)
        paths, sop_uids, series_descs = _extract_dcm_push_info(dcm_paths)
        if dry_run:
            return PushResult(
                ok=True,
                pushed_count=len(paths),
                sop_instance_uids=sop_uids,
                series_descriptions=series_descs,
                message=f"Dry-run validated {len(paths)} DICOM instance(s) for DIMSE push.",
                dry_run=True,
            )

        pn = self._require_pynetdicom()
        import pydicom

        ae = pn["AE"](ae_title=self.profile.calling_ae_title)
        ae.acse_timeout = self.profile.timeout_s
        ae.dimse_timeout = self.profile.timeout_s
        ae.network_timeout = self.profile.timeout_s
        ae.requested_contexts = pn["StoragePresentationContexts"]

        assoc = ae.associate(self.profile.host, self.profile.dimse_port, ae_title=self.profile.ae_title)
        if not assoc.is_established:
            raise PacsConnectionError(
                f"DIMSE C-STORE association failed to {self.profile.host}:{self.profile.dimse_port}"
            )

        pushed = 0
        try:
            for p in paths:
                ds = pydicom.dcmread(str(p))
                status = assoc.send_c_store(ds)
                if status is None or getattr(status, "Status", None) != 0x0000:
                    code = getattr(status, "Status", None)
                    raise PacsError(f"DIMSE C-STORE failed for {p.name} (status={code})")
                pushed += 1
        finally:
            assoc.release()

        return PushResult(
            ok=True,
            pushed_count=pushed,
            sop_instance_uids=sop_uids,
            series_descriptions=series_descs,
            message=f"Pushed {pushed} instance(s) via DIMSE C-STORE.",
            dry_run=False,
        )


# ---------------------------------------------------------------------------
# Hybrid Orthanc adapter (DICOMweb/REST + DIMSE fallback)
# ---------------------------------------------------------------------------
class HybridOrthancAdapter(PacsAdapter):
    """Hybrid adapter combining HTTP (DICOMweb/Orthanc REST) and DIMSE transports."""

    def __init__(self, profile: PacsProfile) -> None:
        super().__init__(profile)
        self.dimse = DimseAdapter(profile)
        self.web: Optional[DicomWebAdapter] = DicomWebAdapter(profile) if profile.http_url else None

    def echo(self) -> HealthCheckResult:
        t0 = time.perf_counter()
        if self.web is None:
            res = self.dimse.echo()
            return HealthCheckResult(
                ok=res.ok,
                profile=self.profile.name,
                protocol="hybrid",
                latency_ms=res.latency_ms,
                message=res.message,
                server_info={"dimse": res.server_info, "http": None},
            )

        http_res = self.web.echo()
        dimse_res = self.dimse.echo()
        ok = http_res.ok or dimse_res.ok
        latency = (time.perf_counter() - t0) * 1000.0
        parts = [
            f"HTTP={http_res.protocol}:{'ok' if http_res.ok else 'fail'}",
            f"DIMSE:{'ok' if dimse_res.ok else 'fail'}",
        ]
        return HealthCheckResult(
            ok=ok,
            profile=self.profile.name,
            protocol="hybrid",
            latency_ms=round(latency, 2),
            message=f"{', '.join(parts)} ({http_res.message}; {dimse_res.message})",
            server_info={
                "http": {"ok": http_res.ok, "protocol": http_res.protocol, "message": http_res.message, **http_res.server_info},
                "dimse": {"ok": dimse_res.ok, "message": dimse_res.message, **dimse_res.server_info},
            },
        )

    def _with_fallback(self, fn: Callable[[PacsAdapter], Any]) -> Any:
        if self.web is None:
            return fn(self.dimse)
        try:
            return fn(self.web)
        except PacsConnectionError as exc:
            _logger.warning("HTTP transport failed (%s); falling back to DIMSE.", exc)
            return fn(self.dimse)

    def find_studies(
        self,
        *,
        patient_id: str = "",
        patient_name: str = "",
        accession_number: str = "",
        study_date: str = "",
        modality: str = "MR",
        body_part_examined: str = "",
        limit: int = 50,
    ) -> list[StudySummary]:
        return self._with_fallback(
            lambda a: a.find_studies(
                patient_id=patient_id,
                patient_name=patient_name,
                accession_number=accession_number,
                study_date=study_date,
                modality=modality,
                body_part_examined=body_part_examined,
                limit=limit,
            )
        )

    def find_series(self, study_instance_uid: str) -> list[SeriesSummary]:
        return self._with_fallback(lambda a: a.find_series(study_instance_uid))

    def pull_series(
        self,
        study_instance_uid: str,
        series_instance_uid: str,
        *,
        dest_dir: Optional[Path] = None,
    ) -> PullResult:
        return _maybe_extract_dixon_water(
            self._with_fallback(
                lambda a: a.pull_series(study_instance_uid, series_instance_uid, dest_dir=dest_dir)
            )
        )

    def push_instances(
        self,
        dcm_paths: Sequence[Path],
        *,
        dry_run: bool = False,
    ) -> PushResult:
        self._enforce_push_allowed(dry_run)
        return self._with_fallback(lambda a: a.push_instances(dcm_paths, dry_run=dry_run))


# ---------------------------------------------------------------------------
# Offline Mock adapter (synthetic MR DICOM generator)
# ---------------------------------------------------------------------------
_MOCK_CATALOG: list[dict[str, Any]] = [
    {
        "study": StudySummary(
            study_instance_uid=f"{_UID_ROOT}.1001",
            patient_id="MOCK_PT_001",
            patient_name="DEMO^NPC_CASE_ONE",
            accession_number="ACC1001",
            study_date="20260115",
            study_description="MRI NASOPHARYNX WITH CONTRAST",
            modalities=["MR"],
            num_series=2,
            body_part_examined="NASOPHARYNX",
            orthanc_id="mock-study-1001",
        ),
        "series": [
            SeriesSummary(
                study_instance_uid=f"{_UID_ROOT}.1001",
                series_instance_uid=f"{_UID_ROOT}.1001.1",
                series_number="4",
                series_description="AX T2 TSE FS",
                protocol_name="T2W_FS_AX",
                modality="MR",
                num_instances=4,
                is_t2w_fs=True,
                body_part_examined="NASOPHARYNX",
                orthanc_id="mock-series-1001-1",
            ),
            SeriesSummary(
                study_instance_uid=f"{_UID_ROOT}.1001",
                series_instance_uid=f"{_UID_ROOT}.1001.2",
                series_number="2",
                series_description="AX T1 TSE",
                protocol_name="T1W_AX",
                modality="MR",
                num_instances=4,
                is_t2w_fs=False,
                body_part_examined="NASOPHARYNX",
                orthanc_id="mock-series-1001-2",
            ),
        ],
    },
    {
        "study": StudySummary(
            study_instance_uid=f"{_UID_ROOT}.1002",
            patient_id="MOCK_PT_002",
            patient_name="DEMO^NPC_CASE_TWO",
            accession_number="ACC1002",
            study_date="20260118",
            study_description="MRI SKULL BASE NPC PROTOCOL",
            modalities=["MR"],
            num_series=2,
            body_part_examined="HEAD AND NECK",
            orthanc_id="mock-study-1002",
        ),
        "series": [
            SeriesSummary(
                study_instance_uid=f"{_UID_ROOT}.1002",
                series_instance_uid=f"{_UID_ROOT}.1002.1",
                series_number="5",
                series_description="Axial T2W SPAIR",
                protocol_name="NP_T2_SPAIR",
                modality="MR",
                num_instances=4,
                is_t2w_fs=True,
                body_part_examined="HEAD AND NECK",
                orthanc_id="mock-series-1002-1",
            ),
            SeriesSummary(
                study_instance_uid=f"{_UID_ROOT}.1002",
                series_instance_uid=f"{_UID_ROOT}.1002.2",
                series_number="7",
                series_description="AX T1+C FS",
                protocol_name="T1_CE_FS",
                modality="MR",
                num_instances=4,
                is_t2w_fs=False,
                body_part_examined="HEAD AND NECK",
                orthanc_id="mock-series-1002-2",
            ),
        ],
    },
]


def _write_synthetic_dicom(
    dest_path: Path,
    study: StudySummary,
    series: SeriesSummary,
    slice_idx: int,
) -> None:
    try:
        import numpy as np
        import pydicom
        from pydicom.dataset import FileDataset, FileMetaDataset
        from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage
    except ImportError:
        # Minimal valid DICOM Part-10 magic header when pydicom is absent
        dest_path.write_bytes(b"\x00" * 128 + b"DICM")
        return

    sop_uid = f"{series.series_instance_uid}.{slice_idx}"
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = MRImageStorage
    file_meta.MediaStorageSOPInstanceUID = sop_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = f"{_UID_ROOT}.1"

    ds = FileDataset(str(dest_path), {}, file_meta=file_meta, preamble=b"\x00" * 128)

    ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = sop_uid
    ds.StudyInstanceUID = study.study_instance_uid
    ds.SeriesInstanceUID = series.series_instance_uid
    ds.PatientID = study.patient_id
    ds.PatientName = study.patient_name
    ds.AccessionNumber = study.accession_number
    ds.StudyDate = study.study_date
    ds.StudyDescription = study.study_description
    ds.SeriesDescription = series.series_description
    ds.ProtocolName = series.protocol_name
    ds.SeriesNumber = int(series.series_number or 1)
    ds.Modality = series.modality or "MR"
    if series.body_part_examined or study.body_part_examined:
        ds.BodyPartExamined = series.body_part_examined or study.body_part_examined
    ds.InstanceNumber = slice_idx

    rows, cols = 16, 16
    ds.Rows = rows
    ds.Columns = cols
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelSpacing = [0.5, 0.5]
    ds.SliceThickness = 4.0
    ds.SpacingBetweenSlices = 4.0
    ds.ImagePositionPatient = [0.0, 0.0, float(slice_idx - 1) * 4.0]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]

    arr = np.full((rows, cols), 100 + slice_idx * 25, dtype=np.uint16)
    arr[4:12, 4:12] = 350 + slice_idx * 25
    ds.PixelData = arr.tobytes()
    try:
        ds.save_as(str(dest_path), enforce_file_format=True)
    except TypeError:
        ds.is_little_endian = True
        ds.is_implicit_VR = False
        ds.save_as(str(dest_path), write_like_original=False)


class MockPacsAdapter(PacsAdapter):
    """Offline synthetic PACS adapter for UI/CLI demos and automated tests."""

    def __init__(self, profile: PacsProfile) -> None:
        super().__init__(profile)
        self.pushed_records: list[dict[str, Any]] = []

    def echo(self) -> HealthCheckResult:
        return HealthCheckResult(
            ok=True,
            profile=self.profile.name,
            protocol="mock",
            latency_ms=0.2,
            message="Mock PACS ready (2 synthetic MR studies)",
            server_info={"studies": len(_MOCK_CATALOG), "offline": True},
        )

    def find_studies(
        self,
        *,
        patient_id: str = "",
        patient_name: str = "",
        accession_number: str = "",
        study_date: str = "",
        modality: str = "MR",
        body_part_examined: str = "",
        limit: int = 50,
    ) -> list[StudySummary]:
        matches: list[StudySummary] = []
        bp_needle = body_part_examined.strip().strip("*").lower()
        pid_needle = patient_id.strip().strip("*").lower()
        pname_needle = patient_name.strip().strip("*").lower()
        for entry in _MOCK_CATALOG:
            st: StudySummary = entry["study"]
            if pid_needle and pid_needle not in st.patient_id.lower():
                continue
            if pname_needle and pname_needle not in st.patient_name.lower():
                continue
            if accession_number and accession_number.lower() not in st.accession_number.lower():
                continue
            if study_date and study_date != st.study_date:
                continue
            if modality and modality.upper() not in [m.upper() for m in st.modalities]:
                continue
            if bp_needle and bp_needle not in st.body_part_examined.lower():
                continue
            matches.append(st)
            if len(matches) >= limit:
                break
        _logger.info(
            "MockPacsAdapter find_studies matched %d study(ies) for query patient_id=%s",
            len(matches),
            redact_phi_value(patient_id) if patient_id else "*",
        )
        return matches

    def find_series(self, study_instance_uid: str) -> list[SeriesSummary]:
        for entry in _MOCK_CATALOG:
            if entry["study"].study_instance_uid == study_instance_uid:
                out: list[SeriesSummary] = []
                for sr in entry["series"]:
                    out.append(
                        SeriesSummary(
                            study_instance_uid=sr.study_instance_uid,
                            series_instance_uid=sr.series_instance_uid,
                            series_number=sr.series_number,
                            series_description=sr.series_description,
                            protocol_name=sr.protocol_name,
                            modality=sr.modality,
                            num_instances=sr.num_instances,
                            is_t2w_fs=_is_t2w_fs_series(sr.series_description, sr.protocol_name),
                            body_part_examined=sr.body_part_examined,
                            orthanc_id=sr.orthanc_id,
                        )
                    )
                return _score_and_sort_series(out)
        return []

    def pull_series(
        self,
        study_instance_uid: str,
        series_instance_uid: str,
        *,
        dest_dir: Optional[Path] = None,
    ) -> PullResult:
        target_study: Optional[StudySummary] = None
        target_series: Optional[SeriesSummary] = None
        for entry in _MOCK_CATALOG:
            if entry["study"].study_instance_uid == study_instance_uid:
                target_study = entry["study"]
                for sr in entry["series"]:
                    if sr.series_instance_uid == series_instance_uid:
                        target_series = SeriesSummary(
                            study_instance_uid=sr.study_instance_uid,
                            series_instance_uid=sr.series_instance_uid,
                            series_number=sr.series_number,
                            series_description=sr.series_description,
                            protocol_name=sr.protocol_name,
                            modality=sr.modality,
                            num_instances=sr.num_instances,
                            is_t2w_fs=_is_t2w_fs_series(sr.series_description, sr.protocol_name),
                            body_part_examined=sr.body_part_examined,
                            orthanc_id=sr.orthanc_id,
                        )
                        target_series = _score_and_sort_series([target_series])[0]
                        break
        if target_study is None or target_series is None:
            raise PacsError(
                f"Mock series not found: study={study_instance_uid} series={series_instance_uid}"
            )

        pull_dir, ephemeral = _make_pull_dir(dest_dir)
        files: list[Path] = []
        n_slices = max(1, target_series.num_instances)
        for idx in range(1, n_slices + 1):
            p = pull_dir / f"im_{idx:05d}.dcm"
            _write_synthetic_dicom(p, target_study, target_series, idx)
            files.append(p)

        return _maybe_extract_dixon_water(
            PullResult(
                study_instance_uid=study_instance_uid,
                series_instance_uid=series_instance_uid,
                dicom_dir=pull_dir,
                files=files,
                series=target_series,
                ephemeral=ephemeral,
            )
        )

    def push_instances(
        self,
        dcm_paths: Sequence[Path],
        *,
        dry_run: bool = False,
    ) -> PushResult:
        self._enforce_push_allowed(dry_run)
        paths, sop_uids, series_descs = _extract_dcm_push_info(dcm_paths)
        if not dry_run:
            self.pushed_records.append(
                {
                    "paths": [str(p) for p in paths],
                    "sop_instance_uids": list(sop_uids),
                    "series_descriptions": list(series_descs),
                    "timestamp": time.time(),
                }
            )
        return PushResult(
            ok=True,
            pushed_count=len(paths),
            sop_instance_uids=sop_uids,
            series_descriptions=series_descs,
            message=(
                f"Dry-run validated {len(paths)} mock DICOM instance(s)."
                if dry_run
                else f"Mock PACS accepted {len(paths)} DICOM instance(s)."
            ),
            dry_run=dry_run,
        )


def create_pacs_client(profile: PacsProfile) -> PacsAdapter:
    """Instantiate the concrete :class:`PacsAdapter` for ``profile``."""
    proto = (profile.protocol or "").strip().lower()
    if proto == "mock":
        return MockPacsAdapter(profile)
    if proto in ("dicomweb", "orthanc_rest"):
        return DicomWebAdapter(profile)
    if proto == "dimse":
        return DimseAdapter(profile)
    if proto == "hybrid":
        return HybridOrthancAdapter(profile)
    raise PacsError(f"Unsupported PACS protocol {profile.protocol!r}")
