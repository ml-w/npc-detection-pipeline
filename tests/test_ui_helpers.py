"""Unit and headless smoke tests for Streamlit UI helpers and results viewer utilities."""
import inspect
import re
import shutil
import subprocess
import sys
import tempfile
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
        assert at.radio[0].options == ["Files", "Folder"]

    def test_initial_render_shows_server_path_when_env_set(self, monkeypatch, tmp_path):
        from streamlit.testing.v1 import AppTest

        monkeypatch.setenv("NPC_UPLOAD_ROOT", str(tmp_path))
        at = AppTest.from_file(str(UI_DIR / "app_streamlit.py"))
        at.run(timeout=15)
        assert not at.exception
        assert at.radio[0].options == ["Files", "Folder", "Server path"]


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
