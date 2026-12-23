"""Unit and headless smoke tests for Streamlit UI helpers and results viewer utilities."""
import ast
import inspect
import io
import re
import shutil
import subprocess
import sys
import tempfile
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_DIR = REPO_ROOT / "ui"
VIEWER_DIR = REPO_ROOT / "discrimination_module" / "ui" / "results_viewer"

for p in (str(REPO_ROOT), str(UI_DIR), str(VIEWER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

pytest.importorskip("streamlit")
pytest.importorskip("cv2")

import app_streamlit  # noqa: E402
import image_utils  # noqa: E402


class _FakeUpload:
    """Minimal UploadedFile stand-in for testing ``_save_uploads``."""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data
        self.size = len(data)

    def getbuffer(self) -> memoryview:
        return memoryview(self._data)


# --------------------------------------------------------------------------------------------------
# _resolve_server_path
# --------------------------------------------------------------------------------------------------
class TestResolveServerPath:
    def test_disabled_when_env_unset(self, monkeypatch, tmp_path):
        monkeypatch.delenv("NPC_UPLOAD_ROOT", raising=False)
        files, err = app_streamlit._resolve_server_path(str(tmp_path))
        assert files == []
        assert err is not None and "NPC_UPLOAD_ROOT" in err

    def test_valid_dir_and_file_inside_root(self, monkeypatch, tmp_path):
        root = tmp_path / "root"
        sub = root / "case1"
        sub.mkdir(parents=True)
        f1 = sub / "b.nii.gz"
        f2 = sub / "a.nii.gz"
        dot = sub / ".hidden"
        f1.write_bytes(b"1")
        f2.write_bytes(b"2")
        dot.write_bytes(b"hidden")

        monkeypatch.setenv("NPC_UPLOAD_ROOT", str(root))

        files, err = app_streamlit._resolve_server_path(str(sub))
        assert err is None
        assert files == [str(f2.resolve()), str(f1.resolve())]

        single, err_single = app_streamlit._resolve_server_path(str(f1))
        assert err_single is None
        assert single == [str(f1.resolve())]

    def test_rejects_outside_root_and_dotdot_traversal(self, monkeypatch, tmp_path):
        root = tmp_path / "root"
        outside = tmp_path / "outside"
        root.mkdir()
        outside.mkdir()
        secret = outside / "secret.nii.gz"
        secret.write_bytes(b"secret")

        monkeypatch.setenv("NPC_UPLOAD_ROOT", str(root))

        files, err = app_streamlit._resolve_server_path(str(outside))
        assert files == [] and err is not None and "must be inside" in err

        files2, err2 = app_streamlit._resolve_server_path(str(root / ".." / "outside" / "secret.nii.gz"))
        assert files2 == [] and err2 is not None and "must be inside" in err2

    def test_rejects_symlink_escape(self, monkeypatch, tmp_path):
        root = tmp_path / "root"
        outside = tmp_path / "outside"
        root.mkdir()
        outside.mkdir()
        target = outside / "leak.nii.gz"
        target.write_bytes(b"leak")
        link = root / "case_link.nii.gz"
        link.symlink_to(target)

        monkeypatch.setenv("NPC_UPLOAD_ROOT", str(root))

        files, err = app_streamlit._resolve_server_path(str(root))
        assert files == []
        assert err is not None and "outside" in err

    @pytest.mark.parametrize("bad", ["", "   ", "/tmp/a\x00b", "/tmp/a\nb", "/tmp/a\x07b", "/tmp/a\x7fb"])
    def test_rejects_empty_nul_and_control_chars(self, monkeypatch, tmp_path, bad):
        monkeypatch.setenv("NPC_UPLOAD_ROOT", str(tmp_path))
        files, err = app_streamlit._resolve_server_path(bad)
        assert files == []
        assert err is not None

    def test_missing_path_and_empty_dir(self, monkeypatch, tmp_path):
        root = tmp_path / "root"
        empty = root / "empty"
        empty.mkdir(parents=True)
        monkeypatch.setenv("NPC_UPLOAD_ROOT", str(root))

        files_missing, err_missing = app_streamlit._resolve_server_path(str(root / "nope"))
        assert files_missing == [] and "not found" in err_missing

        files_empty, err_empty = app_streamlit._resolve_server_path(str(empty))
        assert files_empty == [] and "no files" in err_empty


# --------------------------------------------------------------------------------------------------
# _save_uploads
# --------------------------------------------------------------------------------------------------
class TestSaveUploads:
    def test_sanitizes_traversal_and_preserves_folder_structure(self):
        uploads = [
            _FakeUpload("plain.nii.gz", b"plain"),
            _FakeUpload("case1/T2.nii.gz", b"nested"),
            _FakeUpload("../../etc/passwd", b"traversing"),
            _FakeUpload("/abs/\\..\\..\\evil.dcm", b"slashes"),
        ]
        paths, tmp = app_streamlit._save_uploads(uploads)
        try:
            assert len(paths) == 4
            tmp_resolved = tmp.resolve()
            for p_str in paths:
                p = Path(p_str).resolve()
                assert p.is_file()
                assert p.is_relative_to(tmp_resolved)
            assert Path(paths[1]).parent.name == "case1"
            assert Path(paths[1]).name == "T2.nii.gz"
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------------------------------
# _window
# --------------------------------------------------------------------------------------------------
class TestWindow:
    def test_normal_volume(self):
        vol = np.arange(100, dtype=np.float32)
        lo, hi = app_streamlit._window("h_norm", vol, (25, 99))
        assert hi > lo

    def test_sparse_plateau_falls_back_to_minmax(self):
        vol = np.zeros((10, 10, 10), dtype=np.float32)
        vol[0, 0, 0] = 42.0  # 25th and 99th percentiles are both 0.0
        lo, hi = app_streamlit._window("h_sparse", vol, (25, 99))
        assert (lo, hi) == (0.0, 42.0)

    def test_completely_flat_volume_falls_back_safely(self):
        vol = np.full((8, 8, 8), 5.0, dtype=np.float32)
        lo, hi = app_streamlit._window("h_flat", vol, (25, 99))
        assert lo == 5.0 and hi == 6.0


# --------------------------------------------------------------------------------------------------
# _safe_filename
# --------------------------------------------------------------------------------------------------
class TestSafeFilename:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("NPC_001", "NPC_001"),
            ("../../etc/passwd", "etc_passwd"),
            ("case/with\\slashes\x00and spaces", "case_with_slashesand_spaces"),
            ("...", "case"),
            ("", "case"),
        ],
    )
    def test_sanitization(self, raw, expected):
        assert app_streamlit._safe_filename(raw) == expected


# --------------------------------------------------------------------------------------------------
# results_viewer/image_utils.py get_final_prediction
# --------------------------------------------------------------------------------------------------
def _make_seg_mask(n_voxels_side: int) -> sitk.Image:
    """Create a 1x1x1 mm spacing binary mask containing a cube of ``n_voxels_side^3`` foreground voxels."""
    arr = np.zeros((20, 20, 20), dtype=np.uint8)
    arr[:n_voxels_side, :n_voxels_side, :n_voxels_side] = 1
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((1.0, 1.0, 1.0))
    return img


class TestGetFinalPrediction:
    def test_small_volume_all_branches_no_fallthrough(self):
        # 5^3 = 125 mm^3 (< 500 mm^3 threshold)
        small_seg = _make_seg_mask(5)
        assert image_utils.get_final_prediction(0.20, small_seg) == 3
        # Regression check: 0.45 is inside [0.4, 0.6) uncertainty band, MUST stay 3 (not fall through to 4!)
        assert image_utils.get_final_prediction(0.45, small_seg) == 3
        assert image_utils.get_final_prediction(0.65, small_seg) == 4
        assert image_utils.get_final_prediction(0.20, small_seg, return_text=True) == "non-NPC"
        assert image_utils.get_final_prediction(0.65, small_seg, return_text=True) == "Undetermined"

    def test_large_volume_all_categories(self):
        # 10^3 = 1000 mm^3 (>= 500 mm^3 threshold)
        large_seg = _make_seg_mask(10)
        assert image_utils.get_final_prediction(0.75, large_seg) == 1
        assert image_utils.get_final_prediction(0.25, large_seg) == 2
        assert image_utils.get_final_prediction(0.52, large_seg) == 4
        assert image_utils.get_final_prediction(0.75, large_seg, return_text=True) == "NPC"
        assert image_utils.get_final_prediction(0.25, large_seg, return_text=True) == "non-NPC"
        assert image_utils.get_final_prediction(0.52, large_seg, return_text=True) == "Undetermined"

    def test_none_segment_uses_large_volume_path(self):
        assert image_utils.get_final_prediction(0.80, None) == 1
        assert image_utils.get_final_prediction(0.20, None) == 2
        assert image_utils.get_final_prediction(0.50, None) == 4


# --------------------------------------------------------------------------------------------------
# Headless Streamlit AppTest smoke test
# --------------------------------------------------------------------------------------------------
class TestStreamlitSmoke:
    def test_initial_render_hides_server_path_when_env_unset(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        monkeypatch.delenv("NPC_UPLOAD_ROOT", raising=False)
        at = AppTest.from_file(str(UI_DIR / "app_streamlit.py"))
        at.run(timeout=15)
        assert not at.exception
        expected = ["Files", "Folder"] + (["PACS"] if app_streamlit._pacs_available() else [])
        assert at.radio[0].options == expected

    def test_initial_render_shows_server_path_when_env_set(self, monkeypatch, tmp_path):
        from streamlit.testing.v1 import AppTest

        monkeypatch.setenv("NPC_UPLOAD_ROOT", str(tmp_path))
        at = AppTest.from_file(str(UI_DIR / "app_streamlit.py"))
        at.run(timeout=15)
        assert not at.exception
        expected = ["Files", "Folder", "Server path"] + (["PACS"] if app_streamlit._pacs_available() else [])
        assert at.radio[0].options == expected

    def test_initial_render_without_pacs_hides_pacs_mode(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        monkeypatch.delenv("NPC_UPLOAD_ROOT", raising=False)
        for mod in ("pacs", "pacs.config", "pacs.adapters", "pacs.dicom_export"):
            monkeypatch.setitem(sys.modules, mod, None)
        at = AppTest.from_file(str(UI_DIR / "app_streamlit.py"))
        at.run(timeout=15)
        assert not at.exception
        assert at.radio[0].options == ["Files", "Folder"]

    def test_initial_render_with_stubbed_pacs_shows_and_renders_pacs_mode(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        monkeypatch.delenv("NPC_UPLOAD_ROOT", raising=False)
        mock_profile = SimpleNamespace(
            name="Mock PACS (Demo)",
            protocol="mock",
            host="",
            dimse_port=0,
            ae_title="MOCK_PACS",
            http_url="",
            allow_push=False,
            push_series_prefix="AI NPC Research",
        )

        class _StubClient:
            def echo(self):
                return SimpleNamespace(
                    ok=True,
                    latency_ms=1.0,
                    message="OK",
                    protocol="mock",
                    server_info="MOCK_PACS",
                )

            def find_studies(self, **_kwargs):
                return []

        pacs_pkg = types.ModuleType("pacs")
        pacs_cfg = types.ModuleType("pacs.config")
        pacs_cfg.load_pacs_profiles = lambda include_mock=True: {"Mock PACS (Demo)": mock_profile}
        pacs_adp = types.ModuleType("pacs.adapters")
        pacs_adp.create_pacs_client = lambda profile: _StubClient()
        pacs_exp = types.ModuleType("pacs.dicom_export")
        pacs_exp.export_result_to_dicom_dir = lambda *a, **kw: {}

        monkeypatch.setitem(sys.modules, "pacs", pacs_pkg)
        monkeypatch.setitem(sys.modules, "pacs.config", pacs_cfg)
        monkeypatch.setitem(sys.modules, "pacs.adapters", pacs_adp)
        monkeypatch.setitem(sys.modules, "pacs.dicom_export", pacs_exp)

        at = AppTest.from_file(str(UI_DIR / "app_streamlit.py"))
        at.run(timeout=15)
        assert not at.exception
        assert at.radio[0].options == ["Files", "Folder", "PACS"]

        at.radio[0].set_value("PACS").run(timeout=15)
        assert not at.exception
        assert any(s.label == "PACS profile" for s in at.selectbox)
        assert any(b.label == "Test connection" for b in at.button)
        assert any(b.label == "Search PACS" for b in at.button)


# --------------------------------------------------------------------------------------------------
# PACS Client-Memory Viewer Component
# --------------------------------------------------------------------------------------------------
class TestPacsViewerComponent:
    def test_index_html_offline_and_valid_js(self):
        html_path = UI_DIR / "pacs_viewer" / "index.html"
        assert html_path.is_file()
        html_text = html_path.read_text(encoding="utf-8")

        # Strict offline hospital compliance: zero external HTTP(S) CDN links or URLs
        assert "http://" not in html_text
        assert "https://" not in html_text

        # Required Streamlit component protocol & client cache lifecycle hooks
        for token in (
            "streamlit:componentReady",
            "streamlit:render",
            "streamlit:setFrameHeight",
            "frameCache",
            "beforeunload",
        ):
            assert token in html_text

        match = re.search(r"<script>([\s\S]*)</script>", html_text)
        assert match is not None
        node_bin = shutil.which("node")
        if node_bin:
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8") as tmp:
                tmp.write(match.group(1))
                tmp.flush()
                proc = subprocess.run(
                    [node_bin, "--check", tmp.name],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert proc.returncode == 0, f"node --check failed:\n{proc.stderr}"

    def test_pacs_viewer_exports_render_pacs_viewer(self):
        import pacs_viewer

        assert callable(pacs_viewer.render_pacs_viewer)
        sig = inspect.signature(pacs_viewer.render_pacs_viewer)
        assert list(sig.parameters) == ["manifest", "theme", "height", "key"]

    def test_render_viewer_delegates_to_pacs_component_when_available(self, monkeypatch):
        calls = {}
        fake_manifest = {
            "caseKey": "case_abc",
            "caseId": "NPC_001",
            "nSlices": 8,
        }

        def fake_register(rid, res):
            calls["register"] = (rid, res)
            return fake_manifest

        def fake_render(manifest, *, theme="dark", height=760, key=None):
            calls["render"] = (manifest, theme, height, key)

        monkeypatch.setattr(app_streamlit, "register_pacs_case", fake_register)
        monkeypatch.setattr(app_streamlit, "render_pacs_viewer", fake_render)
        monkeypatch.setattr(app_streamlit.st, "markdown", lambda *a, **kw: None)
        monkeypatch.setattr(app_streamlit.st, "session_state", {"theme": "light"})

        res = SimpleNamespace(case_id="NPC_001")
        # Call underlying unwrapped function directly (st.fragment skips execution in bare mode)
        fn = getattr(app_streamlit.render_viewer, "__wrapped__", app_streamlit.render_viewer)
        fn(res, "rid_123")

        assert calls["register"] == ("rid_123", res)
        assert calls["render"] == (fake_manifest, "light", 760, "pacs_rid_123")

    def test_attention_display_option_collapsed_by_default_in_pacs_viewer(self):
        html_path = UI_DIR / "pacs_viewer" / "index.html"
        html_text = html_path.read_text(encoding="utf-8")

        assert "http://" not in html_text
        assert "https://" not in html_text

        match = re.search(
            r'(<details\b[^>]*id="attn-display-details"[^>]*>)([\s\S]*?)</details>',
            html_text,
        )
        assert match is not None, "Expected <details id=\"attn-display-details\"> element"
        open_tag, body = match.group(1), match.group(2)
        assert "ctrl-collapsible" in open_tag
        assert re.search(r"\bopen\b", open_tag) is None, "Attention Display Option must be collapsed by default"

        summary_match = re.search(r"<summary\b[^>]*>([\s\S]*?)</summary>", body)
        assert summary_match is not None, "Expected <summary> inside attn-display-details"
        summary_html = summary_match.group(1)
        assert "Attention Display Option" in summary_html
        assert 'id="attn-badge"' in summary_html

        assert re.search(r'<input\b[^>]*id="chk-attn"[^>]*\bchecked\b', body) is not None
        for token in (
            'data-mode="mean"',
            'data-mode="max"',
            'data-mode="head"',
            'id="head-slider"',
            'data-cmap="turbo"',
            'data-cmap="inferno"',
            'data-cmap="jet"',
            'id="thr-lo"',
            'id="thr-hi"',
            'id="alpha-slider"',
        ):
            assert token in body

        script_match = re.search(r"<script>([\s\S]*)</script>", html_text)
        assert script_match is not None
        script_text = script_match.group(1)
        assert re.search(
            r'attnDisplayDetails\.addEventListener\(\s*"toggle"[\s\S]*?scheduleHeightSync\(\)',
            script_text,
        ) is not None
        assert 'const baseBadge = state.showAttn && manifest.hasAttention ? modeLabel : "Off";' in script_text
        assert "el.attnBadge.textContent = gridTag ? `${baseBadge} · ${gridSpec.cols}×${gridSpec.rows}` : baseBadge;" in script_text

    def test_legacy_viewer_wraps_attention_controls_in_collapsed_expander(self):
        src = inspect.getsource(app_streamlit._render_legacy_viewer)
        assert 'st.markdown("**Attention overlay**")' not in src

        tree = ast.parse(src)
        matched_with = None
        for node in ast.walk(tree):
            if not isinstance(node, ast.With):
                continue
            for item in node.items:
                expr = item.context_expr
                if (
                    isinstance(expr, ast.Call)
                    and isinstance(expr.func, ast.Attribute)
                    and expr.func.attr == "expander"
                    and isinstance(expr.func.value, ast.Name)
                    and expr.func.value.id == "st"
                    and expr.args
                    and isinstance(expr.args[0], ast.Constant)
                    and expr.args[0].value == "Attention Display Option"
                    and any(
                        kw.arg == "expanded"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is False
                        for kw in expr.keywords
                    )
                ):
                    matched_with = node
                    break
            if matched_with is not None:
                break

        assert matched_with is not None, 'Expected st.expander("Attention Display Option", expanded=False)'
        block_src = ast.unparse(matched_with)
        assert "Show attention overlay" in block_src
        assert "value=True" in block_src
        assert "Attention layers" in block_src
        assert "Attention threshold (0-255)" in block_src
        assert "(40, 255)" in block_src
        assert "Attention opacity" in block_src
        assert "0.5" in block_src
        assert "Tumour outline" not in block_src
        assert "Image window (percentile)" not in block_src


# --------------------------------------------------------------------------------------------------
# PACS Integration Helpers
# --------------------------------------------------------------------------------------------------
class TestPacsHelpers:
    def test_pacs_available_reflects_importability(self, monkeypatch):
        for mod in ("pacs", "pacs.config", "pacs.adapters"):
            monkeypatch.setitem(sys.modules, mod, None)
        assert app_streamlit._pacs_available() is False

        pacs_pkg = types.ModuleType("pacs")
        pacs_cfg = types.ModuleType("pacs.config")
        pacs_cfg.load_pacs_profiles = lambda include_mock=True: {}
        pacs_adp = types.ModuleType("pacs.adapters")
        pacs_adp.create_pacs_client = lambda profile: None
        monkeypatch.setitem(sys.modules, "pacs", pacs_pkg)
        monkeypatch.setitem(sys.modules, "pacs.config", pacs_cfg)
        monkeypatch.setitem(sys.modules, "pacs.adapters", pacs_adp)
        assert app_streamlit._pacs_available() is True

    def test_pacs_series_label_formats_t2w_fs_and_fallback(self):
        s_t2 = SimpleNamespace(
            series_number="4",
            series_description="AX T2 FS",
            protocol_name="T2_TRA_FS",
            modality="MR",
            num_instances=32,
            is_t2w_fs=True,
        )
        assert app_streamlit._pacs_series_label(s_t2) == "#4 · AX T2 FS · MR · 32 instances (T2w-fs)"

        s_plain = SimpleNamespace(
            series_number="",
            series_description="",
            protocol_name="LOCALIZER",
            modality="MR",
            num_instances=1,
            is_t2w_fs=False,
        )
        assert app_streamlit._pacs_series_label(s_plain) == "LOCALIZER · MR · 1 instance"

    def test_collect_source_dicom_files_sources(self, tmp_path):
        dcm1 = tmp_path / "slice1.dcm"
        dcm2 = tmp_path / "slice2.dcm"
        dcm1.write_bytes(b"a")
        dcm2.write_bytes(b"b")
        nii = tmp_path / "vol.nii.gz"
        nii.write_bytes(b"nifti")

        # Non-DICOM cases return empty list even if scan/pacs_source exist
        res_nifti = SimpleNamespace(input_kind="nifti", dicom_tags={})
        assert app_streamlit._collect_source_dicom_files(
            res_nifti,
            scan={"paths": [str(dcm1)]},
            pacs_source={"dicom_files": [str(dcm1)]},
        ) == []

        # PACS pulled source takes precedence when input_kind == "dicom"
        res_dicom = SimpleNamespace(input_kind="dicom", dicom_tags={})
        assert app_streamlit._collect_source_dicom_files(
            res_dicom,
            pacs_source={"dicom_files": [str(dcm1), str(tmp_path / "missing.dcm")]},
        ) == [dcm1]

        # Uploaded scan with multiple series picks selected_series_uid
        ser1 = SimpleNamespace(uid="u1", description="T1", series_number="1", is_t2w_fs=False, files=[dcm1])
        ser2 = SimpleNamespace(uid="u2", description="T2 FS", series_number="2", is_t2w_fs=True, files=[dcm2])
        assert app_streamlit._collect_source_dicom_files(
            res_dicom,
            scan={"series": [ser1, ser2], "paths": [str(dcm1), str(dcm2)]},
            selected_series_uid="u2",
        ) == [dcm2]

        # Fallback to scan paths filters out NIfTI / ZIP files
        assert app_streamlit._collect_source_dicom_files(
            res_dicom,
            scan={"series": [], "paths": [str(nii), str(dcm1)]},
        ) == [dcm1]

    def test_build_dicom_zip_bytes_with_stub_exporter(self, tmp_path):
        src = tmp_path / "src.dcm"
        src.write_bytes(b"src")
        captured = {}

        def fake_export(
            res,
            source_dicoms,
            output_dir,
            *,
            pdf_bytes=None,
            include_pdf=True,
            include_sc=True,
            include_seg=True,
            series_prefix="AI NPC Research",
            colormap="turbo",
        ):
            captured["args"] = (
                res.case_id,
                list(source_dicoms),
                pdf_bytes,
                include_pdf,
                include_sc,
                include_seg,
                series_prefix,
                colormap,
            )
            captured["tmp_dir"] = output_dir
            pdf_dcm = output_dir / "report.dcm"
            sc_dcm = output_dir / "attn_01.dcm"
            pdf_dcm.write_bytes(b"DICM_PDF")
            sc_dcm.write_bytes(b"DICM_SC")
            return {"pdf": [pdf_dcm], "sc": [sc_dcm], "seg": []}

        res = SimpleNamespace(case_id="NPC_001")
        raw_zip = app_streamlit._build_dicom_zip_bytes(
            res,
            [src],
            pdf_bytes=b"%PDF-1.4",
            include_pdf=True,
            include_sc=True,
            include_seg=False,
            series_prefix="AI NPC Research",
            export_fn=fake_export,
        )

        assert captured["args"] == (
            "NPC_001",
            [src],
            b"%PDF-1.4",
            True,
            True,
            False,
            "AI NPC Research",
            "turbo",
        )
        # Ephemeral export directory must be cleaned up immediately after zipping
        assert not captured["tmp_dir"].exists()

        with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
            names = sorted(zf.namelist())
            assert names == ["pdf/report.dcm", "sc/attn_01.dcm"]
            assert zf.read("pdf/report.dcm") == b"DICM_PDF"
            assert zf.read("sc/attn_01.dcm") == b"DICM_SC"

        with pytest.raises(RuntimeError, match="No DICOM artifacts"):
            app_streamlit._build_dicom_zip_bytes(res, [src], export_fn=lambda *a, **kw: {})

    def test_pacs_tag_preview_and_push_guard(self):
        tags = app_streamlit._pacs_series_tag_preview(
            "AI NPC Research",
            include_pdf=True,
            include_sc=True,
            include_seg=False,
        )
        assert tags == [
            "AI NPC Research - Screening Report (PDF)",
            "AI NPC Research - Self-Attention Map (SC)",
        ]

        ro_profile = SimpleNamespace(name="hospital-ro", allow_push=False)
        ok, msg = app_streamlit._can_push_to_pacs(ro_profile, confirmed=True)
        assert ok is False
        assert msg is not None and "allow_push: true" in msg and "hospital-ro" in msg

        rw_profile = SimpleNamespace(name="research-rw", allow_push=True)
        ok_unconfirmed, msg_unconfirmed = app_streamlit._can_push_to_pacs(rw_profile, confirmed=False)
        assert ok_unconfirmed is False
        assert msg_unconfirmed is not None and "research-rw" in msg_unconfirmed

        ok_confirmed, msg_confirmed = app_streamlit._can_push_to_pacs(rw_profile, confirmed=True)
        assert ok_confirmed is True and msg_confirmed is None

    def test_prune_pacs_source_deletes_ephemeral_dir(self, monkeypatch, tmp_path):
        pulled_dir = tmp_path / "pulled_series"
        pulled_dir.mkdir()
        (pulled_dir / "001.dcm").write_bytes(b"dcm")

        cleanup = app_streamlit.SessionCleanup([pulled_dir])
        fake_state = {
            "cleanup": cleanup,
            "pacs_source": {"profile": "mock", "dicom_dir": pulled_dir, "dicom_files": [str(pulled_dir / "001.dcm")]},
        }
        monkeypatch.setattr(app_streamlit.st, "session_state", fake_state)

        app_streamlit._prune_pacs_source()
        assert "pacs_source" not in fake_state
        assert pulled_dir not in cleanup.dirs
        assert not pulled_dir.exists()

    def test_result_card_and_batch_csv_include_lr_merge(self):
        from inference_api import CaseOutcome, InferenceResult

        res_ori_lr = InferenceResult(
            case_id="CASE_LR", score=0.72, decision=True, device="cpu", input_kind="nifti",
            normalized=True, raw_outputs=[0.94, 0.5, 0.8], elapsed_s=1.2, input_hash="h1",
            dual_crop=False, lr_merge=True,
        )
        card_html = app_streamlit._result_card(res_ori_lr)
        assert "L↔R Merge" in card_html
        assert "D1 ±16 px RF" not in card_html

        res_d1_lr = InferenceResult(
            case_id="CASE_D1_LR", score=0.72, decision=True, device="cpu", input_kind="nifti",
            normalized=True, raw_outputs=[0.94, 0.5, 0.8], elapsed_s=3.4, input_hash="h2",
            dual_crop=True, lr_merge=True,
        )
        card_d1_html = app_streamlit._result_card(res_d1_lr)
        assert "D1 ±16 px RF" in card_d1_html
        assert "L↔R Merge" in card_d1_html

        csv_text = app_streamlit._batch_csv([
            CaseOutcome(name="a.nii.gz", result=res_ori_lr),
            CaseOutcome(name="b.nii.gz", result=res_d1_lr),
        ]).decode("utf-8")
        lines = [ln.strip() for ln in csv_text.splitlines() if ln.strip()]
        assert "lr_merge" in lines[0].split(",")
        assert ",no,yes,ok," in lines[1]
        assert ",yes,yes,ok," in lines[2]

    def test_filter_pacs_series_excludes_single_instance_by_default(self):
        s_one_int = SimpleNamespace(series_instance_uid="u1", num_instances=1)
        s_one_str = SimpleNamespace(series_instance_uid="u2", num_instances="1")
        s_two = SimpleNamespace(series_instance_uid="u3", num_instances=2)
        s_many = SimpleNamespace(series_instance_uid="u4", num_instances=32)
        s_zero = SimpleNamespace(series_instance_uid="u5", num_instances=0)
        s_none = SimpleNamespace(series_instance_uid="u6", num_instances=None)
        s_missing = SimpleNamespace(series_instance_uid="u7")

        items = [s_one_int, s_one_str, s_two, s_many, s_zero, s_none, s_missing]
        visible, hidden = app_streamlit._filter_pacs_series(items)
        assert visible == [s_two, s_many, s_zero, s_none, s_missing]
        assert hidden == 2

        visible_all, hidden_all = app_streamlit._filter_pacs_series(
            items, exclude_single_instance=False
        )
        assert visible_all == items
        assert hidden_all == 0

        assert app_streamlit._filter_pacs_series([]) == ([], 0)
        assert app_streamlit._filter_pacs_series([s_one_int, s_one_str]) == ([], 2)

    def test_pacs_series_ui_has_single_instance_filter_and_dixon_toast(self):
        src = inspect.getsource(app_streamlit._render_pacs_source)
        assert "Exclude single-instance series (1 instance)" in src
        assert "value=True" in src
        assert 'key="pacs_exclude_single_instance"' in src
        assert "_filter_series_with_breakdown(" in src or "_filter_pacs_series(" in src
        assert "extracted_contrast" in src
        assert "original_file_count" in src


# --------------------------------------------------------------------------------------------------
# DICOM Tag-Based Series Ranking & Plane/Contrast Filtering UI Helpers
# --------------------------------------------------------------------------------------------------
class TestSeriesRankingUiHelpers:
    def test_filter_series_with_breakdown_hides_single_non_axial_and_contrast(self):
        s_single = SimpleNamespace(uid="s1", num_instances=1, plane="axial", is_post_contrast=False)
        s_single_cor = SimpleNamespace(uid="s2", num_instances=1, plane="coronal", is_post_contrast=True)
        s_cor = SimpleNamespace(uid="s3", num_instances=24, plane="coronal", is_post_contrast=False)
        s_sag = SimpleNamespace(uid="s4", num_instances=20, plane="Sagittal", is_post_contrast=False)
        s_post = SimpleNamespace(uid="s5", num_instances=32, plane="axial", is_post_contrast=True)
        s_axial = SimpleNamespace(uid="s6", num_instances=32, plane="axial", is_post_contrast=False)
        s_oblique = SimpleNamespace(uid="s7", num_instances=28, plane="oblique", is_post_contrast=False)
        s_legacy = SimpleNamespace(uid="s8", num_instances=18)

        items = [s_single, s_single_cor, s_cor, s_sag, s_post, s_axial, s_oblique, s_legacy]

        visible, breakdown = app_streamlit._filter_series_with_breakdown(items)
        assert visible == [s_axial, s_oblique, s_legacy]
        assert breakdown == {
            "single_instance": 2,
            "non_axial": 2,
            "post_contrast": 1,
            "total_hidden": 5,
        }
        assert (
            app_streamlit._format_hidden_series_caption(breakdown)
            == "Hiding 2 single-instance, 2 coronal/sagittal, 1 post-contrast series."
        )

        # _filter_pacs_series stays backward compatible and returns (visible, total_hidden)
        vis_compat, hidden_compat = app_streamlit._filter_pacs_series(items)
        assert vis_compat == [s_axial, s_oblique, s_legacy]
        assert hidden_compat == 5

        # Toggle off plane/contrast filter while keeping single-instance filter on
        vis_no_pc, bd_no_pc = app_streamlit._filter_series_with_breakdown(
            items, exclude_single_instance=True, exclude_non_axial_and_contrast=False
        )
        assert vis_no_pc == [s_cor, s_sag, s_post, s_axial, s_oblique, s_legacy]
        assert bd_no_pc == {"single_instance": 2, "non_axial": 0, "post_contrast": 0, "total_hidden": 2}

        # Toggle off single-instance filter (upload/server path) while keeping plane/contrast filter on
        vis_upload, bd_upload = app_streamlit._filter_series_with_breakdown(
            items, exclude_single_instance=False, exclude_non_axial_and_contrast=True
        )
        assert vis_upload == [s_single, s_axial, s_oblique, s_legacy]
        assert bd_upload == {"single_instance": 0, "non_axial": 3, "post_contrast": 1, "total_hidden": 4}
        assert (
            app_streamlit._format_hidden_series_caption(bd_upload)
            == "Hiding 3 coronal/sagittal, 1 post-contrast series."
        )

        # Toggle both filters off reveals everything
        vis_all, bd_all = app_streamlit._filter_series_with_breakdown(
            items, exclude_single_instance=False, exclude_non_axial_and_contrast=False
        )
        assert vis_all == items
        assert bd_all == {"single_instance": 0, "non_axial": 0, "post_contrast": 0, "total_hidden": 0}
        assert app_streamlit._format_hidden_series_caption(bd_all) == ""

    def test_sort_series_by_rank_orders_best_first_and_preserves_unranked(self):
        # Unranked list retains original order
        u1 = SimpleNamespace(uid="u1", description="First")
        u2 = SimpleNamespace(uid="u2", description="Second")
        assert app_streamlit._sort_series_by_rank([u1, u2]) == [u1, u2]
        assert app_streamlit._sort_series_by_rank([]) == []

        # Ranked list sorts descending by t2w_fs_score and preserves tie-break order
        r_low = SimpleNamespace(uid="r_low", t2w_fs_score=12.0)
        r_tie_a = SimpleNamespace(uid="r_tie_a", t2w_fs_score=80.0)
        r_top = SimpleNamespace(uid="r_top", t2w_fs_score=96.4)
        r_tie_b = SimpleNamespace(uid="r_tie_b", t2w_fs_score=80.0)
        r_mid = SimpleNamespace(uid="r_mid", t2w_fs_score=58.0)
        assert app_streamlit._sort_series_by_rank([r_low, r_tie_a, r_top, r_tie_b, r_mid]) == [
            r_top, r_tie_a, r_tie_b, r_mid, r_low,
        ]

    def test_pacs_and_upload_series_labels_ranked_and_legacy(self):
        p_rec = SimpleNamespace(
            series_number="4",
            series_description="sT2_FS_mDIXON_TRA",
            protocol_name="",
            modality="MR",
            num_instances=32,
            is_t2w_fs=True,
            t2w_fs_score=96.2,
            rank_tier="recommended",
        )
        assert (
            app_streamlit._pacs_series_label(p_rec)
            == "★ [96] #4 · sT2_FS_mDIXON_TRA · MR · 32 instances (Recommended)"
        )

        p_pos = SimpleNamespace(
            series_number="6",
            series_description="T2_TRA",
            protocol_name="",
            modality="MR",
            num_instances=24,
            is_t2w_fs=False,
            t2w_fs_score=57.8,
            rank_tier="possible",
        )
        assert app_streamlit._pacs_series_label(p_pos) == "[58] #6 · T2_TRA · MR · 24 instances (Possible)"

        p_unl = SimpleNamespace(
            series_number="9",
            series_description="T1_TRA",
            protocol_name="",
            modality="MR",
            num_instances=28,
            is_t2w_fs=False,
            t2w_fs_score=12.0,
            rank_tier="unlikely",
        )
        assert app_streamlit._pacs_series_label(p_unl) == "[12] #9 · T1_TRA · MR · 28 instances"

        # Upload / server DicomSeries labels (ranked and legacy)
        d_rec = SimpleNamespace(
            description="sT2_FS_mDIXON_TRA",
            n_files=32,
            is_t2w_fs=True,
            t2w_fs_score=96.0,
            rank_tier="recommended",
        )
        assert app_streamlit._series_label(d_rec) == "★ [96] sT2_FS_mDIXON_TRA · 32 files (Recommended)"

        d_pos = SimpleNamespace(
            description="T2_TRA",
            n_files=24,
            is_t2w_fs=False,
            t2w_fs_score=58.0,
            rank_tier="possible",
        )
        assert app_streamlit._series_label(d_pos) == "[58] T2_TRA · 24 files (Possible)"

        d_unl = SimpleNamespace(
            description="T1_TRA",
            n_files=28,
            is_t2w_fs=False,
            t2w_fs_score=12.0,
            rank_tier="unlikely",
        )
        assert app_streamlit._series_label(d_unl) == "[12] T1_TRA · 28 files"

        d_legacy_t2 = SimpleNamespace(description="AX T2 FS", n_files=30, is_t2w_fs=True)
        assert app_streamlit._series_label(d_legacy_t2) == "AX T2 FS · 30 files (T2w-fs)"

        d_legacy_plain = SimpleNamespace(description="", n_files=12, is_t2w_fs=False)
        assert app_streamlit._series_label(d_legacy_plain) == "(no description) · 12 files"

    def test_format_rank_reasons(self):
        s_full = SimpleNamespace(
            rank_reasons=["MR", "T2w", "mDIXON-W", "Axial (IOP)", "4.0 mm", "32 slices"]
        )
        assert (
            app_streamlit._format_rank_reasons(s_full)
            == "Match reasons: MR · T2w · mDIXON-W · Axial (IOP) · 4.0 mm · 32 slices"
        )
        assert app_streamlit._format_rank_reasons(SimpleNamespace(rank_reasons=[])) == ""
        assert app_streamlit._format_rank_reasons(SimpleNamespace(rank_reasons=None)) == ""
        assert app_streamlit._format_rank_reasons(SimpleNamespace(rank_reasons=["", "  "])) == ""
        assert app_streamlit._format_rank_reasons(SimpleNamespace()) == ""

    def test_pacs_and_upload_ui_wire_plane_contrast_filter_ranking_and_reasons(self):
        pacs_src = inspect.getsource(app_streamlit._render_pacs_source)
        assert "Hide Coronal/Sagittal & Post-Contrast" in pacs_src
        assert "value=True" in pacs_src
        assert 'key="pacs_exclude_non_axial_contrast"' in pacs_src
        assert "_filter_series_with_breakdown(" in pacs_src
        assert "_sort_series_by_rank(" in pacs_src
        assert "_format_rank_reasons(" in pacs_src

        main_src = inspect.getsource(app_streamlit.main)
        assert "Hide Coronal/Sagittal & Post-Contrast" in main_src
        assert "_filter_series_with_breakdown(" in main_src
        assert "_sort_series_by_rank(" in main_src
        assert "_format_rank_reasons(" in main_src


# --------------------------------------------------------------------------------------------------
# Header Design & Responsive Utility Controls
# --------------------------------------------------------------------------------------------------
class TestHeaderDesignAndResponsiveControls:
    def test_header_css_overrides_streamlit_h1_and_matches_utility_buttons(self):
        base = app_streamlit.BASE_CSS
        assert '[data-testid="stMarkdownContainer"] .npc-title' in base
        for decl in (
            "padding: 0 !important;",
            "margin: 0 !important;",
            "font-size: 1.45rem !important;",
            "font-weight: 600 !important;",
            "line-height: 1.2 !important;",
        ):
            assert decl in base

        assert ".st-key-npc_header_bar" in base
        assert "border-bottom: 1px solid var(--npc-line);" in base
        assert ".st-key-npc_header_actions" in base
        assert ".st-key-theme_btn button" in base
        assert '.st-key-clear_cache_action [data-testid="stPopoverButton"]' in base
        assert "white-space: nowrap !important;" in base
        assert "background: var(--npc-surface) !important;" in base
        assert "border: 1px solid var(--npc-line) !important;" in base
        assert "color: var(--npc-ink) !important;" in base

        light = app_streamlit.LIGHT_CSS
        assert '[data-testid="stBaseButton-secondary"]' in light
        assert '[data-testid="stPopoverButton"]' in light

    def test_header_css_hides_utility_button_labels_on_narrow_viewports(self):
        match = re.search(r"@media\s*\(max-width:\s*960px\)\s*\{([\s\S]*?)\n\}", app_streamlit.BASE_CSS)
        assert match is not None, "Expected @media (max-width: 960px) block in BASE_CSS"
        narrow = match.group(1)

        assert '.st-key-theme_btn button [data-testid="stMarkdownContainer"]' in narrow
        assert '.st-key-clear_cache_action [data-testid="stPopoverButton"] [data-testid="stMarkdownContainer"]' in narrow
        assert "display: none !important;" in narrow
        assert '> div:not([data-testid="stMarkdownContainer"])' in narrow
        assert '[data-testid="stIconMaterial"]' in narrow
        assert "margin: 0 !important;" in narrow
        assert "min-width: 40px !important;" in narrow
        assert "width: 40px !important;" in narrow
        assert "padding: 0 !important;" in narrow
        assert "gap: 0 !important;" in narrow
        assert "width: 40px;" in narrow
        assert "height: 40px;" in narrow
        assert "font-size: 1.15rem !important;" in narrow

    def test_render_header_uses_semantic_non_h1_title_and_keyed_action_containers(self):
        svg = app_streamlit._brand_mark_svg()
        assert 'class="npc-mark"' in svg
        assert 'preserveAspectRatio="xMidYMid meet"' in svg
        assert 'aria-hidden="true"' in svg

        src = inspect.getsource(app_streamlit._render_header)
        assert 'role="heading" aria-level="1"' in src
        assert "<h1" not in src
        assert 'key="npc_header_bar"' in src
        assert 'key="npc_header_actions"' in src
        assert 'key="theme_btn"' in src
        assert 'key="clear_cache_action"' in src
        assert src.count("help=") >= 2

        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "popover":
                    assert all(kw.arg != "key" for kw in node.keywords), (
                        "Do not pass key= directly to st.popover (unsupported in Streamlit 1.48.1)"
                    )
                    assert all(
                        not (kw.arg == "use_container_width" and isinstance(kw.value, ast.Constant) and kw.value.value is True)
                        for kw in node.keywords
                    ), "Do not pass use_container_width=True on header st.popover trigger"
                if node.func.attr == "button" and any(
                    kw.arg == "key" and isinstance(kw.value, ast.Constant) and kw.value.value == "theme_btn"
                    for kw in node.keywords
                ):
                    assert all(
                        not (kw.arg == "use_container_width" and isinstance(kw.value, ast.Constant) and kw.value.value is True)
                        for kw in node.keywords
                    ), "Do not pass use_container_width=True on theme_btn"

    def test_apptest_header_renders_and_toggles_theme(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        monkeypatch.delenv("NPC_UPLOAD_ROOT", raising=False)
        at = AppTest.from_file(str(UI_DIR / "app_streamlit.py"))
        at.run(timeout=15)
        assert not at.exception

        all_md = "\n".join(m.value for m in at.markdown)
        for token in ("npc-header", "npc-mark", 'role="heading" aria-level="1"', "Research use only"):
            assert token in all_md

        theme_btns = [b for b in at.button if b.key == "theme_btn"]
        assert len(theme_btns) == 1
        assert theme_btns[0].label == "Light"

        theme_btns[0].click()
        at.run(timeout=15)
        assert not at.exception
        assert at.session_state["theme"] == "light"
        theme_btns_after = [b for b in at.button if b.key == "theme_btn"]
        assert len(theme_btns_after) == 1
        assert theme_btns_after[0].label == "Dark"

    def test_attention_resolution_grid_toggle_in_pacs_viewer_and_legacy_fallback(self):
        html_src = (UI_DIR / "pacs_viewer" / "index.html").read_text(encoding="utf-8")
        # Default-off checkbox sits inside Attention Display Option drawer
        details_start = html_src.index('id="attn-display-details"')
        details_end = html_src.index("</details>", details_start)
        details_block = html_src[details_start:details_end]
        assert 'id="chk-attn-grid"' in details_block
        assert 'id="chk-attn-grid" checked' not in details_block
        assert 'id="attn-grid-caption"' in details_block
        assert "Show attention resolution grid" in details_block
        assert "drawAttentionGrid" in html_src
        assert "manifest.attentionGrid" in html_src

        # Legacy viewer fallback exposes matching checkbox & compositing support
        legacy_src = inspect.getsource(app_streamlit._render_legacy_viewer)
        assert "Show attention resolution grid" in legacy_src

        vol = np.linspace(0.0, 100.0, 320 * 320 * 2, dtype=np.float32).reshape(320, 320, 2)
        attn = np.full((320, 320, 2), 0.5, dtype=np.float32)
        res_orig = SimpleNamespace(volume=vol, segmentation=None, dual_crop=False, lr_merge=False)
        res_d1 = SimpleNamespace(volume=vol, segmentation=None, dual_crop=True, lr_merge=False)
        img_plain = app_streamlit._compose_slice(res_orig, attn, 0, (0.0, 100.0), (40, 255), 0.5, True, False, 1, show_grid=False)
        img_grid_orig = app_streamlit._compose_slice(res_orig, attn, 0, (0.0, 100.0), (40, 255), 0.5, True, False, 1, show_grid=True)
        img_grid_d1 = app_streamlit._compose_slice(res_d1, attn, 0, (0.0, 100.0), (40, 255), 0.5, True, False, 1, show_grid=True)
        assert img_plain.shape == img_grid_orig.shape == img_grid_d1.shape == (320, 320, 3)
        assert not np.array_equal(img_plain, img_grid_orig)
        assert not np.array_equal(img_grid_orig, img_grid_d1)


# --------------------------------------------------------------------------------------------------
# Illustrated Documentation ("How it works") Page
# --------------------------------------------------------------------------------------------------
class TestDocsPage:
    def test_header_docs_button_css_and_no_full_width(self):
        base = app_streamlit.BASE_CSS
        assert ".st-key-docs_btn button" in base
        assert '.st-key-docs_btn [data-testid="stButton"]' in base

        match = re.search(r"@media\s*\(max-width:\s*960px\)\s*\{([\s\S]*?)\n\}", base)
        assert match is not None
        narrow = match.group(1)
        assert '.st-key-docs_btn button [data-testid="stMarkdownContainer"]' in narrow
        assert ".st-key-docs_btn button," in narrow

        src = inspect.getsource(app_streamlit._render_header)
        assert 'key="docs_btn"' in src
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "button"
                and any(
                    kw.arg == "key" and isinstance(kw.value, ast.Constant) and kw.value.value == "docs_btn"
                    for kw in node.keywords
                )
            ):
                assert all(
                    not (
                        kw.arg == "use_container_width"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                    )
                    for kw in node.keywords
                ), "Do not pass use_container_width=True on docs_btn"

    def test_docs_page_offline_svg_integrity_and_unique_defs_ids(self):
        import docs_page

        src = (UI_DIR / "docs_page.py").read_text(encoding="utf-8")
        assert "http://" not in src
        assert "https://" not in src

        builders = docs_page.get_all_svg_builders()
        assert len(builders) == 5

        all_ids: list[str] = []
        for fn in builders:
            svg = fn()
            assert svg.startswith('<svg class="npc-doc-svg" ')
            assert "viewBox=" in svg
            assert "role=\"img\"" in svg
            assert "aria-label=" in svg
            assert "http://" not in svg
            assert "https://" not in svg
            assert "\n\n" not in svg
            assert svg.endswith("</svg>")
            all_ids.extend(re.findall(r'\bid="([^"]+)"', svg))

        # No duplicate SVG <defs> IDs across the 5 inline figures or brand mark
        brand_ids = re.findall(r'\bid="([^"]+)"', app_streamlit._brand_mark_svg())
        combined = all_ids + brand_ids
        assert len(combined) == len(set(combined)), f"Duplicate SVG IDs found: {combined}"

    def test_docs_page_figure_structure_embedded_assets_and_privacy(self):
        import base64
        import docs_page

        # Fig 3 detached from L<->R mirror inset
        fig3 = docs_page.build_discrimination_decision_svg()
        assert "Mirror TTA" not in fig3
        assert "z_flip" not in fig3

        # Fig 4 visually anchored to Fig 3's Transformer block
        fig4 = docs_page.build_attention_pipeline_svg()
        assert "from Fig 3" in fig4
        assert "Transformer block (from Fig 3)" in fig4

        # Fig 5 embeds all 3 local de-identified MRI crops as offline base64 data URIs
        fig5 = docs_page.build_lr_mirror_svg()
        assets_dir = UI_DIR / "assets" / "docs"
        for fname in ("lr_asym_ori.png", "lr_asym_mir.png", "lr_asym_merged.png"):
            path = assets_dir / fname
            assert path.is_file(), f"Missing asset {path}"
            b64_prefix = base64.b64encode(path.read_bytes()).decode("ascii")[:40]
            assert f"data:image/png;base64,{b64_prefix}" in fig5

        # Strict privacy: zero internal cohort or case identifiers anywhere in docs_page.py or Fig 5 visible text/attrs
        src = (UI_DIR / "docs_page.py").read_text(encoding="utf-8")
        fig5_no_b64 = re.sub(r'data:image/png;base64,[A-Za-z0-9+/=]+', "data:image/png;base64,<omitted>", fig5)
        for forbidden_id in ("KWC_NPC_16", "npc_lr_kwc", "KWC"):
            assert forbidden_id.lower() not in src.lower(), f"Internal ID leaked in docs_page.py: {forbidden_id}"
            assert forbidden_id.lower() not in fig5_no_b64.lower(), f"Internal ID leaked in Fig 5: {forbidden_id}"

        # Removed dense option grid comparison / modes table
        assert not hasattr(docs_page, "build_attention_modes_svg")
        assert not hasattr(docs_page, "_render_modes_table")

    def test_docs_page_strict_omission_of_confidence_token(self):
        import docs_page

        forbidden_re = re.compile(
            r"conf_token|confidence[\s_-]+token|confidence[\s_-]+query|conf_rnn|conf_cnn|"
            r"confidence[\s_-]+branch|\bL\s*\+\s*2\b|\+\s*2\s+tokens?",
            re.IGNORECASE,
        )
        src = (UI_DIR / "docs_page.py").read_text(encoding="utf-8")
        match_src = forbidden_re.search(src)
        assert match_src is None, f"Forbidden token reference in docs_page.py: {match_src.group(0)!r}"

        for fn in docs_page.get_all_svg_builders():
            svg = fn()
            match_svg = forbidden_re.search(svg)
            assert match_svg is None, f"Forbidden token reference in {fn.__name__}: {match_svg.group(0)!r}"

    def test_apptest_docs_navigation_and_state_preservation(self, monkeypatch):
        from streamlit.testing.v1 import AppTest
        from inference_api import CaseOutcome, InferenceResult

        monkeypatch.delenv("NPC_UPLOAD_ROOT", raising=False)
        at = AppTest.from_file(str(UI_DIR / "app_streamlit.py"))
        at.run(timeout=15)
        assert not at.exception

        docs_btns = [b for b in at.button if b.key == "docs_btn"]
        assert len(docs_btns) == 1
        assert docs_btns[0].label == "Docs"

        # Seed loaded case results and confirm consulting Docs preserves them
        fake_res = InferenceResult(
            case_id="NPC_KEEP",
            score=0.81,
            decision=True,
            device="cpu",
            input_kind="nifti",
            normalized=True,
            raw_outputs=[1.45, 0.5, 1.2],
            elapsed_s=1.0,
            input_hash="keep_hash",
            dual_crop=False,
            lr_merge=False,
            volume=np.zeros((16, 16, 2), dtype=np.float32),
            attention=np.zeros((2, 16, 16, 2), dtype=np.float32),
        )
        fake_outcomes = [CaseOutcome(name="keep.nii.gz", result=fake_res)]
        at.session_state["outcomes"] = fake_outcomes
        at.session_state["run_id"] = "keep_run"

        docs_btns[0].click()
        at.run(timeout=15)
        assert not at.exception
        assert at.session_state["page"] == "docs"
        # Streamlit <=1.5x AppTest stores query_params values as list[str]; newer versions return str
        assert at.query_params.get("page") in ("docs", ["docs"])
        assert at.session_state["outcomes"] == fake_outcomes
        assert at.session_state["run_id"] == "keep_run"

        all_md = "\n".join(m.value for m in at.markdown)
        assert "How the NPC Detection Pipeline works" in all_md
        assert all_md.count('<svg class="npc-doc-svg"') == 5
        assert "Active case results preserved" in all_md
        for sec_id in ("sec-overview", "sec-prep", "sec-decision", "sec-attention", "sec-enhancement"):
            assert f'id="{sec_id}"' in all_md
        for fig_tag in ("Fig 1", "Fig 2", "Fig 3", "Fig 4", "Fig 5"):
            assert fig_tag in all_md
        assert "L↔R Mirror Merge" in all_md
        assert "KWC_NPC_16" not in all_md
        assert re.search(
            r"conf_token|confidence[\s_-]+token|confidence[\s_-]+query|conf_rnn|conf_cnn|"
            r"confidence[\s_-]+branch|\bL\s*\+\s*2\b|\+\s*2\s+tokens?",
            all_md,
            re.IGNORECASE,
        ) is None

        # Header button swaps to "Screening"
        hdr_btns_docs = [b for b in at.button if b.key == "docs_btn"]
        assert len(hdr_btns_docs) == 1
        assert hdr_btns_docs[0].label == "Screening"

        # Return via top back button on Docs page
        back_top = [b for b in at.button if b.key == "docs_back_top_btn"]
        assert len(back_top) == 1
        back_top[0].click()
        at.run(timeout=15)
        assert not at.exception
        assert at.session_state["page"] == "app"
        assert "page" not in at.query_params
        assert at.session_state["outcomes"] == fake_outcomes
        assert at.session_state["run_id"] == "keep_run"

    def test_apptest_query_param_opens_docs_directly(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        monkeypatch.delenv("NPC_UPLOAD_ROOT", raising=False)
        at = AppTest.from_file(str(UI_DIR / "app_streamlit.py"))
        at.query_params["page"] = "docs"
        at.run(timeout=15)
        assert not at.exception
        assert at.session_state["page"] == "docs"

        all_md = "\n".join(m.value for m in at.markdown)
        assert "How the NPC Detection Pipeline works" in all_md
        assert all_md.count('<svg class="npc-doc-svg"') == 5

    def test_post_inference_preserves_outcomes_after_uploader_unmount(self):
        """Regression: running inference unmounts st.file_uploader for one rerun;
        outcomes must remain preserved on Streamlit >=1.50 when returning."""
        src = inspect.getsource(app_streamlit.main)
        idx_set = src.index('st.session_state["outcomes"] = new_outcomes')
        idx_rerun = src.index("st.rerun()", idx_set)
        post_block = src[idx_set:idx_rerun]
        assert 'st.session_state["_docs_preserved_outcomes"] = True' in post_block





