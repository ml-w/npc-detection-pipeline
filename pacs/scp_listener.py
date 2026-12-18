"""Inbound DICOM C-STORE SCP listener and debounced study worklist queue."""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

from pacs.models import PacsConnectionError, PacsError, WorklistItem
from pacs.phi import get_pacs_logger, redact_phi_value

_logger = get_pacs_logger(__name__)
_PID_MARKER = ".npc_pid"
_VALID_STATUSES = frozenset({"receiving", "ready", "screening", "completed", "failed"})


def _is_t2w_fs(series_desc: str, protocol_name: str) -> bool:
    from inference_api import _is_t2w_fs as _api_is_t2w_fs

    return bool(_api_is_t2w_fs(series_desc or "", protocol_name or ""))


def _make_staging_dir(base_dir: Optional[Path] = None) -> Path:
    if base_dir is not None:
        Path(base_dir).mkdir(parents=True, exist_ok=True)
        d = Path(tempfile.mkdtemp(prefix="npc_pacs_pull_", dir=str(base_dir)))
    else:
        d = Path(tempfile.mkdtemp(prefix="npc_pacs_pull_"))
    try:
        (d / _PID_MARKER).write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass
    return d


def _extract_metadata(ds_or_path: Union[Any, Path, str, dict[str, Any]]) -> dict[str, str]:
    if isinstance(ds_or_path, dict):
        return {
            "study_uid": str(ds_or_path.get("StudyInstanceUID") or ds_or_path.get("study_instance_uid") or "").strip(),
            "series_uid": str(ds_or_path.get("SeriesInstanceUID") or ds_or_path.get("series_instance_uid") or "").strip(),
            "sop_uid": str(ds_or_path.get("SOPInstanceUID") or ds_or_path.get("sop_instance_uid") or "").strip(),
            "patient_id": str(ds_or_path.get("PatientID") or ds_or_path.get("patient_id") or "").strip(),
            "series_desc": str(ds_or_path.get("SeriesDescription") or ds_or_path.get("series_description") or "").strip(),
            "protocol": str(ds_or_path.get("ProtocolName") or ds_or_path.get("protocol_name") or "").strip(),
        }

    if isinstance(ds_or_path, (Path, str)):
        p = Path(ds_or_path)
        if not p.is_file():
            raise PacsError(f"DICOM instance file does not exist: {p}")
        try:
            import pydicom

            ds = pydicom.dcmread(str(p), stop_before_pixels=True, force=True)
            return _extract_metadata(ds)
        except ImportError:
            return {
                "study_uid": "",
                "series_uid": "",
                "sop_uid": "",
                "patient_id": "",
                "series_desc": "",
                "protocol": "",
            }

    return {
        "study_uid": str(getattr(ds_or_path, "StudyInstanceUID", "") or "").strip(),
        "series_uid": str(getattr(ds_or_path, "SeriesInstanceUID", "") or "").strip(),
        "sop_uid": str(getattr(ds_or_path, "SOPInstanceUID", "") or "").strip(),
        "patient_id": str(getattr(ds_or_path, "PatientID", "") or "").strip(),
        "series_desc": str(getattr(ds_or_path, "SeriesDescription", "") or "").strip(),
        "protocol": str(getattr(ds_or_path, "ProtocolName", "") or "").strip(),
    }


def _snapshot(item: WorklistItem) -> WorklistItem:
    return replace(item, series_instance_uids=list(item.series_instance_uids))


class ReceiveWorklist:
    """Thread-safe worklist tracking incoming DICOM instances grouped by StudyInstanceUID."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self._base_dir = Path(base_dir) if base_dir is not None else None
        self._items: dict[str, WorklistItem] = {}

    def record_instance(
        self,
        ds_or_path: Union[Any, Path, str, dict[str, Any]],
        *,
        now: Optional[float] = None,
    ) -> WorklistItem:
        """Record an incoming DICOM Dataset, file path, or metadata dict into the worklist."""
        meta = _extract_metadata(ds_or_path)
        study_uid = meta["study_uid"]
        if not study_uid:
            raise PacsError("Incoming DICOM instance is missing StudyInstanceUID")

        ts = time.time() if now is None else float(now)
        series_uid = meta["series_uid"]
        redacted_pid = redact_phi_value(meta["patient_id"])
        t2_fs = _is_t2w_fs(meta["series_desc"], meta["protocol"])

        with self._lock:
            item = self._items.get(study_uid)
            if item is None:
                staging_dir = _make_staging_dir(self._base_dir)
                item = WorklistItem(
                    study_instance_uid=study_uid,
                    series_instance_uids=[],
                    dicom_dir=staging_dir,
                    status="receiving",
                    received_instances=0,
                    has_t2w_fs=False,
                    created_at=ts,
                    updated_at=ts,
                    patient_id_redacted=redacted_pid,
                    error=None,
                )
                self._items[study_uid] = item
            else:
                item.dicom_dir.mkdir(parents=True, exist_ok=True)
                if item.status in ("completed", "failed"):
                    item.status = "receiving"
                    item.error = None
                if not item.patient_id_redacted and redacted_pid:
                    item.patient_id_redacted = redacted_pid

            idx = item.received_instances + 1
            dest_file = item.dicom_dir / f"im_{idx:05d}.dcm"
            if isinstance(ds_or_path, (Path, str)):
                shutil.copy2(str(ds_or_path), str(dest_file))
            elif isinstance(ds_or_path, dict):
                # Metadata-only simulation without pixel payload
                pass
            else:
                if hasattr(ds_or_path, "save_as"):
                    ds_or_path.save_as(str(dest_file), write_like_original=False)

            item.received_instances = idx
            if series_uid and series_uid not in item.series_instance_uids:
                item.series_instance_uids.append(series_uid)
            if t2_fs:
                item.has_t2w_fs = True
            item.updated_at = ts

            _logger.info(
                "Worklist recorded instance #%d for study=%s patient_id=%s has_t2w_fs=%s",
                item.received_instances,
                study_uid,
                item.patient_id_redacted or "-",
                item.has_t2w_fs,
            )
            return _snapshot(item)

    def poll_ready_studies(
        self,
        timeout_s: float = 10.0,
        *,
        now: Optional[float] = None,
    ) -> list[WorklistItem]:
        """Promote studies quiet for ``timeout_s`` seconds from ``receiving`` to ``ready``."""
        ts = time.time() if now is None else float(now)
        ready: list[WorklistItem] = []
        with self._lock:
            for item in self._items.values():
                if item.status == "receiving" and (ts - item.updated_at) >= float(timeout_s):
                    item.status = "ready"
                    ready.append(_snapshot(item))
        return ready

    def list_items(self, *, status: Optional[str] = None) -> list[WorklistItem]:
        with self._lock:
            items = [
                _snapshot(it)
                for it in self._items.values()
                if status is None or it.status == status
            ]
        items.sort(key=lambda it: it.created_at)
        return items

    def get_item(self, study_uid: str) -> Optional[WorklistItem]:
        with self._lock:
            it = self._items.get(study_uid)
            return _snapshot(it) if it is not None else None

    def mark_status(
        self,
        study_uid: str,
        status: str,
        *,
        error: Optional[str] = None,
    ) -> WorklistItem:
        if status not in _VALID_STATUSES:
            raise PacsError(f"Invalid worklist status {status!r}; expected one of {sorted(_VALID_STATUSES)}")
        with self._lock:
            item = self._items.get(study_uid)
            if item is None:
                raise PacsError(f"Study {study_uid} not found in worklist")
            item.status = status
            item.error = error
            return _snapshot(item)

    def purge_item(self, study_uid: str) -> bool:
        with self._lock:
            item = self._items.pop(study_uid, None)
        if item is None:
            return False
        if item.dicom_dir and Path(item.dicom_dir).exists():
            shutil.rmtree(item.dicom_dir, ignore_errors=True)
        return True

    def purge_all(self) -> int:
        with self._lock:
            uids = list(self._items.keys())
        count = 0
        for uid in uids:
            if self.purge_item(uid):
                count += 1
        return count


class DicomReceiveSCP:
    """C-STORE SCP listener feeding a :class:`ReceiveWorklist` with debounced study readiness."""

    def __init__(
        self,
        port: int = 11112,
        ae_title: str = "NPC_SCREEN",
        *,
        bind_address: str = "0.0.0.0",
        study_timeout_s: float = 10.0,
        worklist: Optional[ReceiveWorklist] = None,
        on_study_ready: Optional[Callable[[WorklistItem], Any]] = None,
    ) -> None:
        self.port = int(port)
        self.ae_title = ae_title
        self.bind_address = bind_address
        self.study_timeout_s = float(study_timeout_s)
        self.worklist = worklist if worklist is not None else ReceiveWorklist()
        self.on_study_ready = on_study_ready

        self._server: Any = None
        self._stop_event = threading.Event()
        self._debounce_thread: Optional[threading.Thread] = None

    def _handle_echo(self, event: Any) -> int:
        return 0x0000

    def _handle_store(self, event: Any) -> int:
        try:
            ds = event.dataset
            ds.file_meta = event.file_meta
            self.worklist.record_instance(ds)
            return 0x0000
        except Exception as exc:
            _logger.error("C-STORE SCP failed to record instance: %s", exc)
            return 0xC000

    def _run_debounce_loop(self) -> None:
        poll_interval = min(1.0, max(0.05, self.study_timeout_s / 4.0))
        while not self._stop_event.wait(poll_interval):
            self._dispatch_ready_studies()

    def _dispatch_ready_studies(self) -> list[WorklistItem]:
        ready = self.worklist.poll_ready_studies(timeout_s=self.study_timeout_s)
        if self.on_study_ready is not None:
            for item in ready:
                try:
                    self.on_study_ready(item)
                except Exception as exc:
                    _logger.error("on_study_ready callback failed for study=%s: %s", item.study_instance_uid, exc)
                    try:
                        self.worklist.mark_status(item.study_instance_uid, "failed", error=str(exc))
                    except PacsError:
                        pass
        return ready

    def start(self, *, block: bool = False) -> None:
        """Start the C-STORE SCP server and background study debounce worker."""
        try:
            from pynetdicom import AE, ALL_TRANSFER_SYNTAXES, AllStoragePresentationContexts, evt
        except ImportError as exc:
            raise PacsConnectionError(
                "DicomReceiveSCP requires pynetdicom. Install with: pip install -e '.[pacs]'"
            ) from exc

        if self._server is not None:
            return

        ae = AE(ae_title=self.ae_title)
        ae.add_supported_context("1.2.840.10008.1.1")  # Verification SOP Class
        for ctx in AllStoragePresentationContexts:
            ae.add_supported_context(ctx.abstract_syntax, ALL_TRANSFER_SYNTAXES)

        handlers = [
            (evt.EVT_C_ECHO, self._handle_echo),
            (evt.EVT_C_STORE, self._handle_store),
        ]
        self._stop_event.clear()
        self._server = ae.start_server(
            (self.bind_address, self.port),
            block=False,
            evt_handlers=handlers,
        )
        self._debounce_thread = threading.Thread(
            target=self._run_debounce_loop,
            name="npc-pacs-scp-debounce",
            daemon=True,
        )
        self._debounce_thread.start()
        _logger.info(
            "DicomReceiveSCP listening on %s:%d (AE=%s, study_timeout_s=%.1f)",
            self.bind_address,
            self.port,
            self.ae_title,
            self.study_timeout_s,
        )
        if block:
            try:
                while not self._stop_event.is_set():
                    time.sleep(0.2)
            except KeyboardInterrupt:
                self.stop()

    def stop(self) -> None:
        """Stop the C-STORE SCP server and debounce thread cleanly."""
        self._stop_event.set()
        if self._server is not None:
            try:
                self._server.shutdown()
            finally:
                self._server = None
        if self._debounce_thread is not None:
            self._debounce_thread.join(timeout=2.0)
            self._debounce_thread = None

    def simulate_incoming_study(
        self,
        dcm_files: Sequence[Union[Path, str, Any, dict[str, Any]]],
        *,
        trigger_ready: bool = True,
    ) -> WorklistItem:
        """Feed local DICOM files/datasets directly into the worklist for offline testing."""
        if not dcm_files:
            raise PacsError("simulate_incoming_study requires at least one DICOM item")

        last_item: Optional[WorklistItem] = None
        base_now = time.time()
        for entry in dcm_files:
            last_item = self.worklist.record_instance(entry, now=base_now)

        assert last_item is not None
        if trigger_ready:
            self.worklist.poll_ready_studies(
                timeout_s=self.study_timeout_s,
                now=base_now + self.study_timeout_s + 0.01,
            )
            updated = self.worklist.get_item(last_item.study_instance_uid)
            if updated is not None:
                last_item = updated
            if self.on_study_ready is not None:
                self.on_study_ready(last_item)
        return last_item

    def __enter__(self) -> "DicomReceiveSCP":
        self.start(block=False)
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()
