"""Offline unit tests for the ``pacs`` package and ``npc-screen pacs`` CLI."""
from __future__ import annotations

import io
import json
import logging
import socket
import struct
import subprocess
import sys
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import requests
from click.testing import CliRunner

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cli_inference  # noqa: E402
import inference_api  # noqa: E402
import pacs  # noqa: E402
from pacs.adapters import (  # noqa: E402
    DicomWebAdapter,
    DimseAdapter,
    HybridOrthancAdapter,
    MockPacsAdapter,
    _parse_multipart_related,
    create_pacs_client,
)
from pacs.config import (  # noqa: E402
    PacsProfile,
    default_config_paths,
    get_pacs_profile,
    load_pacs_profiles,
)
from pacs.models import (  # noqa: E402
    HealthCheckResult,
    PacsAuthError,
    PacsConnectionError,
    PacsError,
    PacsWriteDisabledError,
    PullResult,
    SeriesSummary,
    StudySummary,
)
from pacs.phi import (  # noqa: E402
    PhiRedactingFilter,
    get_pacs_logger,
    redact_phi_value,
    redact_study_dict,
)
from pacs.scp_listener import DicomReceiveSCP, ReceiveWorklist  # noqa: E402


def _clear_pacs_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(__import__("os").environ):
        if key.startswith("NPC_PACS_"):
            monkeypatch.delenv(key, raising=False)


# ---------------------------------------------------------------------------
# 1. Config & Environment Resolution
# ---------------------------------------------------------------------------
class TestPacsConfig:
    def test_allow_push_strict_default_false(self):
        prof = PacsProfile(name="test", host="192.0.2.10")
        assert prof.allow_push is False
        assert prof.verify_tls is True
        assert prof.protocol == "hybrid"

    def test_invalid_protocol_or_retrieve_method_raises(self):
        with pytest.raises(PacsError):
            PacsProfile(name="bad", protocol="ftp")
        with pytest.raises(PacsError):
            PacsProfile(name="bad2", retrieve_method="wado-uri")

    def test_secret_env_resolution(self, monkeypatch):
        monkeypatch.setenv("TEST_PACS_USER", "svc_user")
        monkeypatch.setenv("TEST_PACS_PASS", "demo_secret_token")
        monkeypatch.setenv("TEST_PACS_BEARER", "jwt_demo_val")
        prof = PacsProfile(
            name="secure",
            username="env:TEST_PACS_USER",
            password="env:TEST_PACS_PASS",
            bearer_token="env:TEST_PACS_BEARER",
        )
        assert prof.resolved_username() == "svc_user"
        assert prof.resolved_password() == "demo_secret_token"
        assert prof.resolved_bearer_token() == "jwt_demo_val"
        assert "demo_secret_token" not in repr(prof)
        assert "jwt_demo_val" not in repr(prof)

    def test_yaml_loading_and_precedence(self, tmp_path, monkeypatch):
        _clear_pacs_env(monkeypatch)
        monkeypatch.chdir(tmp_path)

        cfg = tmp_path / "custom.yaml"
        cfg.write_text(
            """
default_profile: hospital_a
profiles:
  hospital_a:
    protocol: hybrid
    host: 192.0.2.20
    dimse_port: 4242
    ae_title: ORTHANC_A
    http_url: https://pacs.example.test/orthanc
    username: env:HOSP_USER
    password: env:HOSP_PASS
    verify_tls: false
    unknown_future_key: ignored
  hospital_b:
    protocol: dicomweb
    http_url: https://pacs-b.example.test
    allow_push: true
""",
            encoding="utf-8",
        )
        monkeypatch.setenv("HOSP_USER", "reader")
        monkeypatch.setenv("HOSP_PASS", "reader_pass")

        profiles = load_pacs_profiles(config_path=cfg)
        assert set(profiles) == {"hospital_a", "hospital_b", "mock"}
        assert profiles["hospital_a"].allow_push is False
        assert profiles["hospital_a"].verify_tls is False
        assert profiles["hospital_a"].resolved_username() == "reader"
        assert profiles["hospital_b"].allow_push is True

        assert get_pacs_profile(config_path=cfg).name == "hospital_a"
        monkeypatch.setenv("NPC_PACS_PROFILE", "hospital_b")
        assert get_pacs_profile(config_path=cfg).name == "hospital_b"

        no_mock = load_pacs_profiles(config_path=cfg, include_mock=False)
        assert "mock" not in no_mock

    def test_default_config_paths_and_local_yaml(self, tmp_path, monkeypatch):
        _clear_pacs_env(monkeypatch)
        monkeypatch.chdir(tmp_path)
        local_cfg = tmp_path / "pacs.local.yaml"
        local_cfg.write_text(
            "orthanc_local:\n  protocol: orthanc_rest\n  http_url: http://127.0.0.1:8042\n",
            encoding="utf-8",
        )
        paths = default_config_paths()
        assert paths[0] == local_cfg
        prof = get_pacs_profile()
        assert prof.name == "orthanc_local"
        assert prof.protocol == "orthanc_rest"

        env_cfg = tmp_path / "env_override.yaml"
        env_cfg.write_text(
            "from_env_cfg:\n  protocol: dimse\n  host: 192.0.2.55\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("NPC_PACS_CONFIG", str(env_cfg))
        assert get_pacs_profile().name == "from_env_cfg"

    def test_zero_file_env_var_profile(self, tmp_path, monkeypatch):
        _clear_pacs_env(monkeypatch)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        monkeypatch.setenv("NPC_PACS_HOST", "192.0.2.30")
        monkeypatch.setenv("NPC_PACS_DIMSE_PORT", "104")
        monkeypatch.setenv("NPC_PACS_AE_TITLE", "TEST_SCP")
        monkeypatch.setenv("NPC_PACS_HTTP_URL", "https://pacs.example.test")
        monkeypatch.setenv("NPC_PACS_VERIFY_TLS", "false")
        monkeypatch.setenv("NPC_PACS_ALLOW_PUSH", "false")

        prof = get_pacs_profile()
        assert prof.name == "env"
        assert prof.host == "192.0.2.30"
        assert prof.dimse_port == 104
        assert prof.ae_title == "TEST_SCP"
        assert prof.verify_tls is False
        assert prof.allow_push is False

    def test_missing_explicit_config_or_profile_raises(self, tmp_path, monkeypatch):
        _clear_pacs_env(monkeypatch)
        with pytest.raises(PacsError):
            load_pacs_profiles(config_path=tmp_path / "missing.yaml")
        with pytest.raises(PacsError):
            get_pacs_profile(name="nonexistent")


# ---------------------------------------------------------------------------
# 2. PHI Redaction & Ephemeral Pull Storage
# ---------------------------------------------------------------------------
class TestPhiAndCleanup:
    def test_redact_phi_value(self):
        assert redact_phi_value("") == ""
        assert redact_phi_value("   ") == ""
        tok1 = redact_phi_value("PAT-12345")
        tok2 = redact_phi_value("PAT-12345")
        assert tok1 == tok2
        assert tok1.startswith("PHI#")
        assert len(tok1) == 12
        assert "PAT-12345" not in tok1
        assert redact_phi_value("ACC-9", prefix="ACC").startswith("ACC#")

    def test_redact_study_dict_non_mutating(self):
        original = {
            "patient_id": "P001",
            "patient_name": "DOE^JANE",
            "accession_number": "ACC01",
            "patient_birth_date": "19800101",
            "PatientID": "P001",
            "PatientName": {"Alphabetic": "DOE^JANE"},
            "AccessionNumber": "ACC01",
            "PatientBirthDate": "19800101",
            "study_instance_uid": "1.2.3.4",
            "nested": [{"patient_id": "P002"}],
        }
        redacted = redact_study_dict(original)
        assert original["patient_id"] == "P001"
        assert redacted["study_instance_uid"] == "1.2.3.4"
        for val in ("P001", "DOE^JANE", "ACC01", "19800101", "P002"):
            assert val not in json.dumps(redacted)
        assert redacted["patient_id"].startswith("PHI#")
        assert redacted["PatientName"]["Alphabetic"].startswith("PHI#")
        assert redacted["nested"][0]["patient_id"].startswith("PHI#")

    def test_phi_redacting_filter_and_logger_idempotency(self):
        logger = get_pacs_logger("npc_pipeline.test_phi")
        logger_again = get_pacs_logger("npc_pipeline.test_phi")
        assert logger is logger_again
        assert sum(isinstance(f, PhiRedactingFilter) for f in logger.filters) == 1

        records: list[str] = []

        class _MemHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(self.format(record))

        handler = _MemHandler()
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
        try:
            logger.info(
                "Query patient_id=%s PatientName='%s' password=secret_pw https://user:secret@pacs.example.test",
                "REAL_PID_99",
                "REAL^NAME",
            )
        finally:
            logger.removeHandler(handler)

        assert len(records) == 1
        msg = records[0]
        assert "REAL_PID_99" not in msg
        assert "REAL^NAME" not in msg
        assert "secret_pw" not in msg
        assert "user:secret" not in msg
        assert "PHI#" in msg

    def test_temp_dir_prefix_registered_and_pull_result_cleanup(self, tmp_path):
        assert "npc_pacs_pull_" in inference_api.TEMP_DIR_PREFIXES

        ephemeral_dir = tmp_path / "npc_pacs_pull_test"
        ephemeral_dir.mkdir()
        (ephemeral_dir / "im_00001.dcm").write_bytes(b"test")
        with PullResult("1.2", "1.2.1", ephemeral_dir, [ephemeral_dir / "im_00001.dcm"], ephemeral=True):
            assert ephemeral_dir.is_dir()
        assert not ephemeral_dir.exists()

        persist_dir = tmp_path / "keep_me"
        persist_dir.mkdir()
        with PullResult("1.2", "1.2.1", persist_dir, [], ephemeral=False):
            pass
        assert persist_dir.is_dir()


# ---------------------------------------------------------------------------
# 3. MockPacsAdapter
# ---------------------------------------------------------------------------
class TestMockPacsAdapter:
    def test_echo_search_series_and_pull(self, tmp_path):
        prof = get_pacs_profile("mock")
        client = create_pacs_client(prof)
        assert isinstance(client, MockPacsAdapter)

        hc = client.echo()
        assert hc.ok is True and hc.protocol == "mock"

        studies = client.find_studies()
        assert len(studies) == 2
        filtered = client.find_studies(accession_number="ACC1002")
        assert len(filtered) == 1
        assert filtered[0].study_instance_uid == studies[1].study_instance_uid

        series = client.find_series(studies[0].study_instance_uid)
        assert len(series) == 2
        t2_series = [s for s in series if s.is_t2w_fs]
        non_t2 = [s for s in series if not s.is_t2w_fs]
        assert len(t2_series) == 1 and len(non_t2) == 1

        with client.pull_series(studies[0].study_instance_uid, t2_series[0].series_instance_uid) as pulled:
            assert pulled.ephemeral is True
            assert pulled.dicom_dir.name.startswith("npc_pacs_pull_")
            assert (pulled.dicom_dir / ".npc_pid").is_file()
            assert len(pulled.files) == 4
            for f in pulled.files:
                assert f.is_file()
            pulled_path = pulled.dicom_dir
        assert not pulled_path.exists()

        persist = client.pull_series(
            studies[0].study_instance_uid,
            t2_series[0].series_instance_uid,
            dest_dir=tmp_path / "saved_series",
        )
        assert persist.ephemeral is False
        assert persist.dicom_dir.is_dir()
        persist.cleanup()
        assert persist.dicom_dir.is_dir()

    def test_mock_pull_writes_valid_pydicom_files(self, tmp_path):
        pydicom = pytest.importorskip("pydicom")
        client = create_pacs_client(get_pacs_profile("mock"))
        studies = client.find_studies()
        series = [s for s in client.find_series(studies[0].study_instance_uid) if s.is_t2w_fs]
        pulled = client.pull_series(
            studies[0].study_instance_uid,
            series[0].series_instance_uid,
            dest_dir=tmp_path / "dcm",
        )
        ds = pydicom.dcmread(str(pulled.files[0]))
        assert ds.StudyInstanceUID == studies[0].study_instance_uid
        assert ds.SeriesInstanceUID == series[0].series_instance_uid
        assert ds.Modality == "MR"
        assert ds.pixel_array.shape == (16, 16)

    def test_mock_push_enforcement_and_recording(self, tmp_path):
        dcm = tmp_path / "sample.dcm"
        dcm.write_bytes(b"\x00" * 128 + b"DICM")

        locked_prof = PacsProfile(name="locked_mock", protocol="mock", allow_push=False)
        locked_client = create_pacs_client(locked_prof)
        with pytest.raises(PacsWriteDisabledError):
            locked_client.push_instances([dcm], dry_run=False)

        dry = locked_client.push_instances([dcm], dry_run=True)
        assert dry.ok and dry.dry_run and dry.pushed_count == 1
        assert locked_client.pushed_records == []

        open_client = create_pacs_client(get_pacs_profile("mock"))
        res = open_client.push_instances([dcm], dry_run=False)
        assert res.ok and not res.dry_run and res.pushed_count == 1
        assert len(open_client.pushed_records) == 1


# ---------------------------------------------------------------------------
# 4. DicomWebAdapter (QIDO-RS / WADO-RS / STOW-RS + Orthanc REST fallback)
# ---------------------------------------------------------------------------
def _fake_response(status_code=200, *, json_data=None, content=b"", headers=None, text=""):
    resp = SimpleNamespace(
        status_code=status_code,
        headers=headers or {},
        content=content,
        text=text,
    )
    if json_data is not None:
        raw = json.dumps(json_data).encode("utf-8")
        resp.content = raw
        resp.text = raw.decode("utf-8")
        resp.json = lambda: json_data
    else:
        resp.json = lambda: json.loads(resp.content.decode("utf-8")) if resp.content else {}
    return resp


class TestDicomWebAdapter:
    def test_multipart_parser_handles_quoted_and_unquoted_boundaries(self):
        body = (
            b"--my_bound\r\nContent-Type: application/dicom\r\n\r\nPAYLOAD1\r\n"
            b"--my_bound\r\nContent-Type: application/dicom\r\n\r\nPAYLOAD2\r\n"
            b"--my_bound--\r\n"
        )
        parts = _parse_multipart_related('multipart/related; type="application/dicom"; boundary="my_bound"', body)
        assert parts == [b"PAYLOAD1", b"PAYLOAD2"]
        single = _parse_multipart_related("application/dicom", b"SINGLE")
        assert single == [b"SINGLE"]

    def test_qido_wado_stow_and_auth_tls_config(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DW_TOKEN", "bearer_123")
        prof = PacsProfile(
            name="dw",
            protocol="dicomweb",
            http_url="https://pacs.example.test/orthanc",
            dicomweb_prefix="/dicom-web",
            bearer_token="env:DW_TOKEN",
            ca_bundle="/etc/ssl/demo-ca.pem",
            allow_push=True,
        )
        adapter = DicomWebAdapter(prof)
        assert adapter.session.headers["Authorization"] == "Bearer bearer_123"
        assert adapter.session.verify == "/etc/ssl/demo-ca.pem"

        calls: list[tuple[str, str]] = []

        def fake_request(method, url, **kwargs):
            calls.append((method, url))
            if method == "GET" and url.endswith("/studies") and kwargs.get("params", {}).get("limit") == 1:
                return _fake_response(200, json_data=[])
            if method == "GET" and url.endswith("/studies"):
                return _fake_response(
                    200,
                    json_data=[
                        {
                            "0020000D": {"Value": ["1.2.840.10"]},
                            "00100020": {"Value": ["PT10"]},
                            "00100010": {"Value": [{"Alphabetic": "TEST^PATIENT"}]},
                            "00080050": {"Value": ["ACC10"]},
                            "00080020": {"Value": ["20260201"]},
                            "00081030": {"Value": ["MRI NP"]},
                            "00080061": {"Value": ["MR"]},
                            "00201206": {"Value": [2]},
                        }
                    ],
                )
            if method == "GET" and url.endswith("/studies/1.2.840.10/series"):
                return _fake_response(
                    200,
                    json_data=[
                        {
                            "0020000E": {"Value": ["1.2.840.10.1"]},
                            "0008103E": {"Value": ["AX T2 TSE FS"]},
                            "00181030": {"Value": ["T2W_FS"]},
                            "00080060": {"Value": ["MR"]},
                            "00200011": {"Value": ["3"]},
                            "00201209": {"Value": [2]},
                        }
                    ],
                )
            if method == "GET" and url.endswith("/studies/1.2.840.10/series/1.2.840.10.1"):
                body = (
                    b"--wado1\r\nContent-Type: application/dicom\r\n\r\nDICM_A\r\n"
                    b"--wado1\r\nContent-Type: application/dicom\r\n\r\nDICM_B\r\n"
                    b"--wado1--\r\n"
                )
                return _fake_response(
                    200,
                    content=body,
                    headers={"Content-Type": 'multipart/related; type="application/dicom"; boundary=wado1'},
                )
            if method == "POST" and url.endswith("/studies"):
                return _fake_response(200, json_data={"00081199": {}})
            raise AssertionError(f"Unexpected call {method} {url}")

        monkeypatch.setattr(adapter.session, "request", fake_request)

        hc = adapter.echo()
        assert hc.ok and hc.protocol == "dicomweb"

        studies = adapter.find_studies(patient_id="PT10")
        assert len(studies) == 1
        assert studies[0].patient_name == "TEST^PATIENT"

        series = adapter.find_series("1.2.840.10")
        assert len(series) == 1 and series[0].is_t2w_fs is True

        with adapter.pull_series("1.2.840.10", "1.2.840.10.1") as pulled:
            assert [p.read_bytes() for p in pulled.files] == [b"DICM_A", b"DICM_B"]
            ephemeral_path = pulled.dicom_dir
        assert not ephemeral_path.exists()

        dcm = tmp_path / "out.dcm"
        dcm.write_bytes(b"\x00" * 128 + b"DICM")
        push_res = adapter.push_instances([dcm])
        assert push_res.ok and push_res.pushed_count == 1
        assert ("POST", "https://pacs.example.test/orthanc/dicom-web/studies") in calls

    def test_orthanc_rest_fallback_on_404(self, tmp_path, monkeypatch):
        prof = PacsProfile(
            name="orthanc_fb",
            protocol="dicomweb",
            http_url="http://127.0.0.1:8042",
            allow_push=True,
        )
        adapter = DicomWebAdapter(prof)

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            zf.writestr("series/0001.dcm", b"ORTHANC_DCM_1")
            zf.writestr("series/0002.dcm", b"ORTHANC_DCM_2")
        zip_bytes = zip_buf.getvalue()

        def fake_request(method, url, **kwargs):
            if "/dicom-web/" in url:
                return _fake_response(404, text="Not Found")
            if url.endswith("/system"):
                return _fake_response(200, json_data={"Name": "Orthanc", "Version": "1.12.4"})
            if url.endswith("/tools/find") and kwargs["json"]["Level"] == "Study":
                return _fake_response(
                    200,
                    json_data=[
                        {
                            "ID": "orth-st-1",
                            "MainDicomTags": {
                                "StudyInstanceUID": "1.2.3.100",
                                "AccessionNumber": "ACC99",
                                "StudyDate": "20260205",
                                "ModalitiesInStudy": "MR",
                            },
                            "PatientMainDicomTags": {"PatientID": "PT99", "PatientName": "DOE^JOHN"},
                            "Series": ["orth-sr-1"],
                        }
                    ],
                )
            if url.endswith("/tools/find") and kwargs["json"]["Level"] == "Series":
                return _fake_response(
                    200,
                    json_data=[
                        {
                            "ID": "orth-sr-1",
                            "MainDicomTags": {
                                "SeriesInstanceUID": "1.2.3.100.1",
                                "SeriesDescription": "Ax T2 SPAIR",
                                "SeriesNumber": "5",
                                "Modality": "MR",
                            },
                            "Instances": ["inst-1", "inst-2"],
                        }
                    ],
                )
            if url.endswith("/series/orth-sr-1/archive"):
                return _fake_response(200, content=zip_bytes)
            if url.endswith("/instances"):
                return _fake_response(200, json_data={"ID": "inst-new"})
            raise AssertionError(f"Unexpected REST call {method} {url}")

        monkeypatch.setattr(adapter.session, "request", fake_request)

        hc = adapter.echo()
        assert hc.ok and hc.protocol == "orthanc_rest"
        assert "1.12.4" in hc.message

        studies = adapter.find_studies()
        assert len(studies) == 1 and studies[0].orthanc_id == "orth-st-1"

        series = adapter.find_series("1.2.3.100")
        assert len(series) == 1 and series[0].is_t2w_fs and series[0].orthanc_id == "orth-sr-1"

        with adapter.pull_series("1.2.3.100", "1.2.3.100.1") as pulled:
            assert [p.read_bytes() for p in pulled.files] == [b"ORTHANC_DCM_1", b"ORTHANC_DCM_2"]

        dcm = tmp_path / "sc.dcm"
        dcm.write_bytes(b"\x00" * 128 + b"DICM")
        push_res = adapter.push_instances([dcm])
        assert push_res.ok and push_res.pushed_count == 1

    def test_orthanc_zip_slip_rejected(self, monkeypatch):
        prof = PacsProfile(name="rest", protocol="orthanc_rest", http_url="http://127.0.0.1:8042")
        adapter = DicomWebAdapter(prof)

        bad_zip = io.BytesIO()
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("../../evil.dcm", b"BAD")

        def fake_request(method, url, **kwargs):
            if url.endswith("/tools/find"):
                return _fake_response(
                    200,
                    json_data=[
                        {"ID": "orth-sr-1", "MainDicomTags": {"SeriesInstanceUID": "1.2.3.1"}}
                    ],
                )
            if url.endswith("/series/orth-sr-1/archive"):
                return _fake_response(200, content=bad_zip.getvalue())
            raise AssertionError(f"Unexpected {method} {url}")

        monkeypatch.setattr(adapter.session, "request", fake_request)
        with pytest.raises(PacsError, match="Unsafe archive"):
            adapter.pull_series("1.2.3", "1.2.3.1")

    def test_auth_connection_and_allow_push_errors(self, tmp_path, monkeypatch):
        prof = PacsProfile(name="dw_err", protocol="dicomweb", http_url="https://pacs.example.test")
        adapter = DicomWebAdapter(prof)

        dcm = tmp_path / "f.dcm"
        dcm.write_bytes(b"x")
        called = []

        def fail_if_called(*args, **kwargs):
            called.append(True)
            raise AssertionError("Should not perform HTTP calls when allow_push=False")

        monkeypatch.setattr(adapter.session, "request", fail_if_called)
        with pytest.raises(PacsWriteDisabledError):
            adapter.push_instances([dcm])
        assert called == []

        monkeypatch.setattr(adapter.session, "request", lambda *a, **k: _fake_response(401, text="Unauthorized"))
        with pytest.raises(PacsAuthError):
            adapter.find_studies()
        hc_auth = adapter.echo()
        assert hc_auth.ok is False and hc_auth.server_info["error_type"] == "PacsAuthError"

        def raise_ssl(*a, **k):
            raise requests.exceptions.SSLError("self-signed cert")

        monkeypatch.setattr(adapter.session, "request", raise_ssl)
        with pytest.raises(PacsConnectionError):
            adapter.find_studies()


# ---------------------------------------------------------------------------
# 5. DimseAdapter & HybridOrthancAdapter
# ---------------------------------------------------------------------------
def _start_fake_dicom_echo_server(accept: bool = True):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def _serve():
        conn, _addr = srv.accept()
        with conn:
            hdr = conn.recv(6)
            if len(hdr) < 6:
                return
            _ptype, _res, length = struct.unpack(">BBI", hdr)
            payload = b""
            while len(payload) < length:
                chunk = conn.recv(length - len(payload))
                if not chunk:
                    break
                payload += chunk
            if not accept:
                conn.sendall(struct.pack(">BBI", 0x03, 0, 4) + bytes([0, 1, 1, 1]))
                return

            # Send minimal A-ASSOCIATE-AC
            ac_var = struct.pack(">HH", 1, 0) + b"ORTHANC         " + b"NPC_SCREEN      " + b"\x00" * 32
            conn.sendall(struct.pack(">BBI", 0x02, 0, len(ac_var)) + ac_var)

            # Read P-DATA-TF C-ECHO-RQ
            phdr = conn.recv(6)
            if len(phdr) == 6:
                _pt, _r, plen = struct.unpack(">BBI", phdr)
                _ = conn.recv(plen)
                # Build C-ECHO-RSP (0x8030) with Status=0x0000
                body = (
                    struct.pack("<HHI", 0x0000, 0x0100, 2) + struct.pack("<H", 0x8030)
                    + struct.pack("<HHI", 0x0000, 0x0120, 2) + struct.pack("<H", 1)
                    + struct.pack("<HHI", 0x0000, 0x0800, 2) + struct.pack("<H", 0x0101)
                    + struct.pack("<HHI", 0x0000, 0x0900, 2) + struct.pack("<H", 0x0000)
                )
                cmd = struct.pack("<HHI", 0x0000, 0x0000, 4) + struct.pack("<I", len(body)) + body
                pdv_data = struct.pack(">BB", 1, 0x03) + cmd
                pdv = struct.pack(">I", len(pdv_data)) + pdv_data
                conn.sendall(struct.pack(">BBI", 0x04, 0, len(pdv)) + pdv)
                try:
                    conn.recv(10)
                except OSError:
                    pass

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    return srv, port, t


class TestDimseAndHybrid:
    def test_pure_python_dicom_echo_accept_and_reject(self, monkeypatch):
        monkeypatch.setattr("pacs.adapters._load_pynetdicom", lambda: None)

        srv, port, t = _start_fake_dicom_echo_server(accept=True)
        try:
            prof = PacsProfile(name="dimse_ok", protocol="dimse", host="127.0.0.1", dimse_port=port)
            res = DimseAdapter(prof).echo()
            assert res.ok is True
            assert res.server_info["pynetdicom"] is False
        finally:
            t.join(timeout=2.0)
            srv.close()

        srv_rj, port_rj, t_rj = _start_fake_dicom_echo_server(accept=False)
        try:
            prof_rj = PacsProfile(name="dimse_rj", protocol="dimse", host="127.0.0.1", dimse_port=port_rj)
            res_rj = DimseAdapter(prof_rj).echo()
            assert res_rj.ok is False
            assert "rejected" in res_rj.message.lower()
        finally:
            t_rj.join(timeout=2.0)
            srv_rj.close()

    def test_dimse_without_pynetdicom_errors_and_allow_push_guard(self, tmp_path, monkeypatch):
        monkeypatch.setattr("pacs.adapters._load_pynetdicom", lambda: None)
        dcm = tmp_path / "x.dcm"
        dcm.write_bytes(b"\x00" * 128 + b"DICM")

        locked = DimseAdapter(PacsProfile(name="d1", protocol="dimse", allow_push=False))
        with pytest.raises(PacsWriteDisabledError):
            locked.push_instances([dcm])

        unlocked = DimseAdapter(PacsProfile(name="d2", protocol="dimse", allow_push=True))
        dry = unlocked.push_instances([dcm], dry_run=True)
        assert dry.ok and dry.dry_run

        with pytest.raises(PacsConnectionError, match="pynetdicom"):
            unlocked.find_studies()
        with pytest.raises(PacsConnectionError, match="pynetdicom"):
            unlocked.find_series("1.2.3")
        with pytest.raises(PacsConnectionError, match="pynetdicom"):
            unlocked.pull_series("1.2.3", "1.2.3.1")
        with pytest.raises(PacsConnectionError, match="pynetdicom"):
            unlocked.push_instances([dcm], dry_run=False)

    def test_dimse_with_mocked_pynetdicom(self, monkeypatch):
        class _FakeAssoc:
            is_established = True

            def send_c_echo(self):
                return SimpleNamespace(Status=0x0000)

            def release(self):
                pass

        class _FakeAE:
            def __init__(self, ae_title=""):
                self.ae_title = ae_title
                self.requested_contexts = []

            def add_requested_context(self, *a, **k):
                pass

            def associate(self, *a, **k):
                return _FakeAssoc()

        monkeypatch.setattr(
            "pacs.adapters._load_pynetdicom",
            lambda: {
                "AE": _FakeAE,
                "ALL_TRANSFER_SYNTAXES": [],
                "StoragePresentationContexts": [],
                "VerificationPresentationContexts": [],
                "evt": SimpleNamespace(EVT_C_STORE="evt"),
                "StudyRootFind": "find",
                "StudyRootGet": "get",
                "StudyRootMove": "move",
            },
        )
        res = DimseAdapter(PacsProfile(name="d", protocol="dimse")).echo()
        assert res.ok is True and res.server_info["pynetdicom"] is True

    def test_hybrid_adapter_echo_and_fallback(self, tmp_path, monkeypatch):
        prof = PacsProfile(
            name="hyb",
            protocol="hybrid",
            host="192.0.2.40",
            http_url="http://192.0.2.40:8042",
            allow_push=False,
        )
        hyb = HybridOrthancAdapter(prof)
        assert hyb.web is not None

        monkeypatch.setattr(
            hyb.web,
            "echo",
            lambda: HealthCheckResult(False, "hyb", "dicomweb", 5.0, "HTTP down"),
        )
        monkeypatch.setattr(
            hyb.dimse,
            "echo",
            lambda: HealthCheckResult(True, "hyb", "dimse", 3.0, "DIMSE up"),
        )
        hc = hyb.echo()
        assert hc.ok is True
        assert hc.server_info["http"]["ok"] is False
        assert hc.server_info["dimse"]["ok"] is True

        # HTTP connection error falls back to DIMSE
        monkeypatch.setattr(
            hyb.web,
            "find_studies",
            lambda **kw: (_ for _ in ()).throw(PacsConnectionError("HTTP unreachable")),
        )
        monkeypatch.setattr(
            hyb.dimse,
            "find_studies",
            lambda **kw: [StudySummary(study_instance_uid="1.2.3.dimse")],
        )
        studies = hyb.find_studies()
        assert [s.study_instance_uid for s in studies] == ["1.2.3.dimse"]

        # Auth error is NOT masked by DIMSE fallback
        monkeypatch.setattr(
            hyb.web,
            "find_series",
            lambda uid: (_ for _ in ()).throw(PacsAuthError("401 Unauthorized")),
        )
        with pytest.raises(PacsAuthError):
            hyb.find_series("1.2.3")

        # allow_push=False enforced immediately
        dcm = tmp_path / "a.dcm"
        dcm.write_bytes(b"x")
        with pytest.raises(PacsWriteDisabledError):
            hyb.push_instances([dcm])

        # Hybrid without http_url goes straight to DIMSE
        hyb_no_http = HybridOrthancAdapter(PacsProfile(name="hyb_dimse", protocol="hybrid", http_url=""))
        assert hyb_no_http.web is None
        monkeypatch.setattr(hyb_no_http.dimse, "find_series", lambda uid: [SeriesSummary(uid, f"{uid}.1")])
        assert len(hyb_no_http.find_series("1.2.9")) == 1


# ---------------------------------------------------------------------------
# 6. ReceiveWorklist & DicomReceiveSCP
# ---------------------------------------------------------------------------
class TestScpWorklist:
    def test_worklist_grouping_phi_redaction_debounce_and_purge(self, tmp_path):
        wl = ReceiveWorklist(base_dir=tmp_path)
        item1 = wl.record_instance(
            {
                "StudyInstanceUID": "1.2.840.99",
                "SeriesInstanceUID": "1.2.840.99.1",
                "PatientID": "REAL_PT_555",
                "SeriesDescription": "AX T1 TSE",
            },
            now=100.0,
        )
        assert item1.status == "receiving"
        assert item1.has_t2w_fs is False
        assert item1.patient_id_redacted.startswith("PHI#")
        assert "REAL_PT_555" not in item1.patient_id_redacted
        assert item1.dicom_dir.name.startswith("npc_pacs_pull_")

        # Add a T2w-fs series to the same study before timeout
        item2 = wl.record_instance(
            {
                "StudyInstanceUID": "1.2.840.99",
                "SeriesInstanceUID": "1.2.840.99.2",
                "PatientID": "REAL_PT_555",
                "SeriesDescription": "AX T2 TSE FS",
            },
            now=105.0,
        )
        assert item2.received_instances == 2
        assert item2.series_instance_uids == ["1.2.840.99.1", "1.2.840.99.2"]
        assert item2.has_t2w_fs is True

        # Not ready yet after 5s (timeout 10s)
        assert wl.poll_ready_studies(timeout_s=10.0, now=110.0) == []
        # Ready after 10s quiet since 105.0
        ready = wl.poll_ready_studies(timeout_s=10.0, now=115.0)
        assert len(ready) == 1 and ready[0].status == "ready"

        wl.mark_status("1.2.840.99", "screening")
        wl.mark_status("1.2.840.99", "completed")
        assert wl.get_item("1.2.840.99").status == "completed"

        with pytest.raises(PacsError):
            wl.mark_status("1.2.840.99", "bogus_status")

        staging = item2.dicom_dir
        assert staging.is_dir()
        assert wl.purge_item("1.2.840.99") is True
        assert not staging.exists()
        assert wl.list_items() == []

    def test_scp_simulate_incoming_study_and_start_error_without_pynetdicom(self, tmp_path):
        pydicom = pytest.importorskip("pydicom")
        # Pull real synthetic DICOM files from MockPacsAdapter
        mock_client = create_pacs_client(get_pacs_profile("mock"))
        studies = mock_client.find_studies()
        series = [s for s in mock_client.find_series(studies[0].study_instance_uid) if s.is_t2w_fs]
        pulled = mock_client.pull_series(
            studies[0].study_instance_uid,
            series[0].series_instance_uid,
            dest_dir=tmp_path / "src",
        )

        ready_events = []
        scp = DicomReceiveSCP(
            study_timeout_s=2.0,
            worklist=ReceiveWorklist(base_dir=tmp_path / "wl"),
            on_study_ready=ready_events.append,
        )
        item = scp.simulate_incoming_study(pulled.files, trigger_ready=True)
        assert item.status == "ready"
        assert item.received_instances == len(pulled.files)
        assert item.has_t2w_fs is True
        assert len(ready_events) == 1
        assert (item.dicom_dir / "im_00001.dcm").is_file()
        assert pydicom.dcmread(str(item.dicom_dir / "im_00001.dcm")).StudyInstanceUID == studies[0].study_instance_uid
        scp.worklist.purge_all()

    def test_scp_start_requires_pynetdicom(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def block_pynetdicom(name, *args, **kwargs):
            if name == "pynetdicom" or name.startswith("pynetdicom."):
                raise ImportError("No module named 'pynetdicom'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", block_pynetdicom)
        scp = DicomReceiveSCP()
        with pytest.raises(PacsConnectionError, match="pynetdicom"):
            scp.start()


# ---------------------------------------------------------------------------
# 7. CLI (`npc-screen pacs`) & Lazy Import Preservation
# ---------------------------------------------------------------------------
class TestPacsCli:
    def test_cli_inference_does_not_eagerly_import_pacs(self):
        code = (
            "import sys, cli_inference\n"
            "bad = [m for m in ('pacs', 'torch', 'streamlit', 'cv2', 'matplotlib', 'gradio') if m in sys.modules]\n"
            "print(bad)"
        )
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        assert out.stdout.strip() == "[]"

    def test_cli_echo_and_search(self):
        runner = CliRunner()
        res = runner.invoke(cli_inference.cli, ["pacs", "echo", "--profile", "mock", "--json"])
        assert res.exit_code == 0, res.output
        data = json.loads(res.output)
        assert data["ok"] is True and data["protocol"] == "mock"

        sr_studies = runner.invoke(cli_inference.cli, ["pacs", "search", "--profile", "mock", "--json"])
        assert sr_studies.exit_code == 0, sr_studies.output
        studies = json.loads(sr_studies.output)
        assert len(studies) == 2

        study_uid = studies[0]["study_instance_uid"]
        sr_series = runner.invoke(
            cli_inference.cli,
            ["pacs", "search", "--profile", "mock", "--study-uid", study_uid, "--json"],
        )
        assert sr_series.exit_code == 0, sr_series.output
        series = json.loads(sr_series.output)
        assert any(s["is_t2w_fs"] for s in series)

    def test_cli_pull_ephemeral_output_dir_screen_and_push_guard(self, tmp_path, monkeypatch):
        runner = CliRunner()
        studies = create_pacs_client(get_pacs_profile("mock")).find_studies()
        study_uid = studies[0].study_instance_uid

        # Ephemeral pull
        res_eph = runner.invoke(cli_inference.cli, ["pacs", "pull", study_uid, "--profile", "mock", "--json"])
        assert res_eph.exit_code == 0, res_eph.output
        payload_eph = json.loads(res_eph.output)
        assert payload_eph["ephemeral"] is True
        assert payload_eph["num_files"] == 4

        # Persistent --output-dir pull
        out_dir = tmp_path / "pulled_dcm"
        res_out = runner.invoke(
            cli_inference.cli,
            ["pacs", "pull", study_uid, "--profile", "mock", "--output-dir", str(out_dir), "--json"],
        )
        assert res_out.exit_code == 0, res_out.output
        payload_out = json.loads(res_out.output)
        assert payload_out["ephemeral"] is False
        assert len(list(out_dir.glob("*.dcm"))) == 4

        # --screen path with mocked inference_api.run_inference
        fake_res = inference_api.InferenceResult(
            case_id="NPC0001",
            score=0.88,
            decision=True,
            device="cpu",
            input_kind="dicom",
            normalized=True,
            raw_outputs=[2.0, 0.7, 1.8],
            elapsed_s=0.12,
            input_hash="deadbeef",
            dual_crop=False,
        )
        monkeypatch.setattr(inference_api, "run_inference", lambda *a, **k: fake_res)
        res_scr = runner.invoke(
            cli_inference.cli,
            ["pacs", "pull", study_uid, "--profile", "mock", "--screen", "--json"],
        )
        assert res_scr.exit_code == 0, res_scr.output
        payload_scr = json.loads(res_scr.output)
        assert payload_scr["screening"]["score"] == pytest.approx(0.88)
        assert payload_scr["screening"]["decision"] is True

        # --push refused when allow_push=False
        cfg = tmp_path / "locked.yaml"
        cfg.write_text(
            "locked:\n  protocol: mock\n  allow_push: false\n",
            encoding="utf-8",
        )
        res_locked = runner.invoke(
            cli_inference.cli,
            ["pacs", "pull", study_uid, "--profile", "locked", "--config", str(cfg), "--screen", "--push"],
        )
        assert res_locked.exit_code != 0
        assert "allow_push=False" in res_locked.output

    def test_pacs_example_yaml_loads_cleanly_without_unknown_key_warnings(self, caplog):
        from pacs.config import load_pacs_profiles

        example_path = Path(__file__).resolve().parent.parent / "pacs.example.yaml"
        assert example_path.is_file()
        with caplog.at_level("WARNING", logger="npc_pipeline.pacs.config"):
            profiles = load_pacs_profiles(example_path, include_mock=False)
        assert not caplog.records
        assert set(profiles.keys()) == {"orthanc_research", "hospital_dimse", "dicomweb_cloud"}
        orth = profiles["orthanc_research"]
        assert orth.protocol == "hybrid"
        assert orth.host == "pacs.example.org"
        assert orth.dimse_port == 4242
        assert orth.ae_title == "ORTHANC"
        assert orth.calling_ae_title == "NPC_PIPELINE"
        assert orth.http_url == "https://pacs.example.org:8042"
        assert orth.allow_push is False

    def test_pacs_pull_screen_export_and_push_end_to_end(self, tmp_path, monkeypatch):
        pytest.importorskip("pydicom")
        import numpy as np
        import SimpleITK as sitk
        from click.testing import CliRunner
        import cli_inference
        import inference_api

        runner = CliRunner()
        res_s = runner.invoke(cli_inference.cli, ["pacs", "search", "--profile", "mock", "--json"])
        study_uid = json.loads(res_s.output)[0]["study_instance_uid"]

        vol = np.linspace(0, 500, 16 * 16 * 4, dtype=np.float32).reshape(16, 16, 4)
        attn = np.full((2, 16, 16, 4), 400, dtype=np.int16)
        seg = np.zeros((16, 16, 4), dtype=np.uint8)
        seg[4:12, 4:12, 1:3] = 1
        seg_img = sitk.GetImageFromArray(np.transpose(seg, (2, 1, 0)))

        fake_res = inference_api.InferenceResult(
            case_id="NPC0001",
            score=0.91,
            decision=True,
            device="cpu",
            input_kind="dicom",
            normalized=True,
            raw_outputs=[2.1, 0.8, 1.9],
            elapsed_s=0.1,
            input_hash="abcd1234",
            dual_crop=False,
            volume=vol,
            attention=attn,
            segmentation=seg,
            segmentation_image=seg_img,
        )
        monkeypatch.setattr(inference_api, "run_inference", lambda *a, **k: fake_res)
        export_dir = tmp_path / "exported_dcm"
        res_push = runner.invoke(
            cli_inference.cli,
            [
                "pacs",
                "pull",
                study_uid,
                "--profile",
                "mock",
                "--screen",
                "--export-dcm",
                str(export_dir),
                "--push",
                "--push-sc",
                "--push-seg",
                "--json",
            ],
        )
        assert res_push.exit_code == 0, res_push.output
        payload = json.loads(res_push.output)
        assert len(payload["exported_files"]) >= 2
        assert payload["push"]["ok"] is True
        assert payload["push"]["pushed_count"] == len(payload["exported_files"])

    def test_pacs_search_scan_position_and_patient_name(self):
        from click.testing import CliRunner
        import cli_inference

        runner = CliRunner()
        res_bp = runner.invoke(
            cli_inference.cli,
            ["pacs", "search", "--profile", "mock", "--scan-position", "NASOPHARYNX", "--json"],
        )
        assert res_bp.exit_code == 0, res_bp.output
        items = json.loads(res_bp.output)
        assert len(items) == 1
        assert items[0]["body_part_examined"] == "NASOPHARYNX"
        assert items[0]["patient_name"] == "DEMO^NPC_CASE_ONE"

        res_name = runner.invoke(
            cli_inference.cli,
            ["pacs", "search", "--profile", "mock", "--patient-name", "CASE_TWO", "--json"],
        )
        assert res_name.exit_code == 0, res_name.output
        items2 = json.loads(res_name.output)
        assert len(items2) == 1
        assert items2[0]["body_part_examined"] == "HEAD AND NECK"


def test_dimse_cget_negotiates_raw_data_and_retries_discovered_private_sops(tmp_path, monkeypatch):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset

    from pacs.adapters import DimseAdapter

    prof = PacsProfile(
        name="dimse_test",
        protocol="dimse",
        host="127.0.0.1",
        dimse_port=4242,
        ae_title="ORTHANC",
        calling_ae_title="NPC_SCREEN",
        retrieve_method="c-get",
    )
    adapter = DimseAdapter(prof)

    private_sop = "1.3.46.670589.11.0.0.12.1"
    mr_sop = "1.2.840.10008.5.1.4.1.1.4"
    raw_sop = "1.2.840.10008.5.1.4.1.1.66"
    seen_contexts: list[list[tuple[str, list[str]]]] = []

    class _FakeDataset:
        def __init__(self, label: str):
            self.label = label
            self.file_meta = None

        def save_as(self, path, **_kwargs):
            Path(path).write_bytes(self.label.encode("utf-8"))

    class _FakeAssoc:
        def __init__(self, ae_contexts, handlers):
            self.is_established = True
            self._contexts = ae_contexts
            self._handlers = handlers

        def send_c_find(self, _ds, _model):
            for sop in (mr_sop, private_sop):
                st = SimpleNamespace(Status=0xFF00)
                ident = Dataset()
                ident.SOPClassUID = sop
                yield st, ident
            yield SimpleNamespace(Status=0x0000), None

        def send_c_get(self, _ds, _model):
            sop_set = {str(s) for s, _ts in self._contexts}
            store_cb = dict(self._handlers).get("EVT_C_STORE")
            assert store_cb is not None
            # Simulate Orthanc aborting immediately with 0xC000 when private_sop is missing.
            if private_sop not in sop_set:
                store_cb(SimpleNamespace(dataset=_FakeDataset("partial_1"), file_meta=None))
                yield SimpleNamespace(Status=0xFF00, NumberOfFailedSuboperations=0), None
                yield SimpleNamespace(Status=0xC000, NumberOfFailedSuboperations=1), None
                return
            for i in range(3):
                store_cb(SimpleNamespace(dataset=_FakeDataset(f"ok_{i}"), file_meta=None))
            yield SimpleNamespace(Status=0x0000, NumberOfFailedSuboperations=0), None

        def release(self):
            return None

    class _FakeAE:
        def __init__(self, ae_title=""):
            self.ae_title = ae_title
            self.contexts: list[tuple[str, list[str]]] = []

        def add_requested_context(self, sop, ts=None):
            self.contexts.append((str(sop), [str(t) for t in (ts or [])]))

        def associate(self, _host, _port, ae_title="", ext_neg=None, evt_handlers=None):
            seen_contexts.append(list(self.contexts))
            return _FakeAssoc(self.contexts, evt_handlers or [])

    fake_pn = {
        "AE": _FakeAE,
        "evt": SimpleNamespace(EVT_C_STORE="EVT_C_STORE"),
        "StudyRootFind": "1.2.840.10008.5.1.4.1.2.2.1",
        "StudyRootGet": "1.2.840.10008.5.1.4.1.2.2.3",
        "StudyRootMove": "1.2.840.10008.5.1.4.1.2.2.2",
        "build_role": lambda sop, scp_role=True: (str(sop), scp_role),
    }
    monkeypatch.setattr(adapter, "_require_pynetdicom", lambda: fake_pn)

    res = adapter.pull_series("1.2.3.study", "1.2.3.series", dest_dir=tmp_path / "out")
    # Attempt 1 (C-GET default) + IMAGE-level C-FIND discovery + Attempt 2 (C-GET retry)
    assert len(seen_contexts) == 3
    attempt1_sops = {s for s, _ in seen_contexts[0]}
    assert mr_sop in attempt1_sops
    assert raw_sop in attempt1_sops
    assert len(seen_contexts[0]) <= 128

    attempt2_sops = {s for s, _ in seen_contexts[2]}
    assert private_sop in attempt2_sops
    assert len(seen_contexts[2]) <= 128

    # Partial file from Attempt 1 must be cleaned before Attempt 2 saves 3 files.
    assert len(res.files) == 3
    assert [p.read_bytes() for p in res.files] == [b"ok_0", b"ok_1", b"ok_2"]

