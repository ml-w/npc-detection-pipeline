"""Unit tests for Wave 1 P0 fixes across inference_api, localisation_module, rAIdiologist, and data_preparation."""
import ast
import gzip
import importlib
import os
import subprocess
import sys
import time
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import inference_api as api  # noqa: E402


def _write_nifti(path: Path, shape=(8, 8, 4), pixel_id=sitk.sitkFloat32, fill=1.0, vector=False) -> Path:
    if vector:
        arr = np.ones((shape[2], shape[1], shape[0], 3), dtype=np.float32) * fill
        img = sitk.GetImageFromArray(arr, isVector=True)
    else:
        arr = np.ones((shape[2], shape[1], shape[0]), dtype=np.float32) * fill
        img = sitk.Cast(sitk.GetImageFromArray(arr), pixel_id)
    sitk.WriteImage(img, str(path))
    return path


@pytest.fixture
def fake_models_dir(tmp_path):
    models = tmp_path / "models_weights"
    (models / "Normalization-T2w-fs").mkdir(parents=True)
    (models / "checkpoints").mkdir(parents=True)
    (models / "checkpoints" / "NPC_segment_T2WFS_v1.0.pt").write_bytes(b"seg_ckpt")
    return models


# --------------------------------------------------------------------------------------------------
# 1. Uncompressed .nii staging & fast-path bypass
# --------------------------------------------------------------------------------------------------
class TestUncompressedNiiAndPreprocess:
    def test_raw_bypass_fast_path_returns_original_nii_without_copy_or_cache(self, tmp_path, fake_models_dir, monkeypatch):
        nii = _write_nifti(tmp_path / "raw_case.nii")
        set_calls = []
        monkeypatch.setattr(api, "_set_preprocess_cache", lambda *a, **k: set_calls.append(a))

        warns = []
        out_nii, out_seg, ran_norm = api._real_preprocess(
            "nifti", [nii], False, tmp_path / "work", fake_models_dir, warns, lambda f, m: None,
            localize=False, use_cache=True,
        )
        assert out_nii == nii
        assert out_seg is None
        assert ran_norm is False
        assert warns and "Localisation skipped" in warns[0]
        assert set_calls == []
        assert not (tmp_path / "work" / "real_in").exists()

    def test_stage_nifti_gz_compresses_uncompressed_nii_validly(self, tmp_path):
        src_nii = _write_nifti(tmp_path / "plain.nii", shape=(6, 7, 4), fill=3.5)
        dst_gz = tmp_path / "staged" / "NPC0001.nii.gz"
        api._stage_nifti_gz(src_nii, dst_gz)
        assert dst_gz.is_file()
        # Must be valid gzip and readable by SimpleITK
        with gzip.open(dst_gz, "rb") as gz:
            assert len(gz.read(16)) > 0
        loaded = sitk.ReadImage(str(dst_gz))
        assert loaded.GetSize() == (6, 7, 4)

    def test_real_preprocess_stages_uncompressed_nii_and_precomputed_seg_as_valid_gzip(
        self, tmp_path, fake_models_dir, monkeypatch
    ):
        src_nii = _write_nifti(tmp_path / "input.nii", shape=(6, 6, 4), fill=2.0)
        pre_seg = _write_nifti(tmp_path / "mask.nii", shape=(6, 6, 4), pixel_id=sitk.sitkUInt8, fill=1.0)

        # Stub mnts + cli_inference so _real_preprocess runs through staging without needing torch
        mnts_mod = types.ModuleType("mnts")
        mnts_logger_mod = types.ModuleType("mnts.mnts_logger")

        class _DummyLogger:
            def __init__(self, *a, **k):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        mnts_logger_mod.MNTSLogger = _DummyLogger
        mnts_mod.mnts_logger = mnts_logger_mod
        monkeypatch.setitem(sys.modules, "mnts", mnts_mod)
        monkeypatch.setitem(sys.modules, "mnts.mnts_logger", mnts_logger_mod)

        cli_stub = types.ModuleType("cli_inference")
        cli_stub._LOCTEXTHIST_ASSETS = tmp_path
        monkeypatch.setitem(sys.modules, "cli_inference", cli_stub)

        work = tmp_path / "work"
        out_nii, out_seg, ran_norm = api._real_preprocess(
            "nifti", [src_nii], False, work, fake_models_dir, [], lambda f, m: None,
            localize=True, use_cache=False, precomputed_seg=pre_seg,
        )
        assert ran_norm is False
        assert out_nii.name.endswith(".nii.gz")
        assert out_seg is not None and out_seg.name.endswith(".nii.gz")
        assert sitk.ReadImage(str(out_nii)).GetSize() == (6, 6, 4)
        assert sitk.ReadImage(str(out_seg)).GetSize() == (6, 6, 4)

    def test_preprocess_cache_preserves_nii_extension(self, tmp_path, monkeypatch):
        monkeypatch.setattr(api, "PREPROCESS_CACHE_DIR", tmp_path / "pp_cache")
        nii = _write_nifti(tmp_path / "plain.nii")
        seg = _write_nifti(tmp_path / "seg.nii", pixel_id=sitk.sitkUInt8)
        api._set_preprocess_cache("abc1234567890000", nii, seg, False, [])
        hit = api._get_preprocess_cache("abc1234567890000")
        assert hit is not None
        c_nii, c_seg, c_ran, _ = hit
        assert c_nii.name == "normalized.nii"
        assert c_seg.name == "segmentation.nii"
        assert c_ran is False


# --------------------------------------------------------------------------------------------------
# 2. Security & Input Validation Hardening
# --------------------------------------------------------------------------------------------------
class TestSecurityAndValidation:
    def test_safe_extract_wraps_bad_zip_into_input_error(self, tmp_path):
        bad = tmp_path / "corrupt.zip"
        bad.write_bytes(b"not a zip archive")
        with pytest.raises(api.InputError, match="Cannot read zip archive"):
            api._safe_extract(bad, tmp_path / "out")

    def test_safe_extract_zip_slip_raises_even_with_dot_segment(self, tmp_path):
        zpath = tmp_path / "evil.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr("../escape.dcm", b"evil")
        with pytest.raises(api.InputError, match="Unsafe path"):
            api._safe_extract(zpath, tmp_path / "out")

    def test_safe_extract_skips_macosx_and_dot_prefixed_segments(self, tmp_path):
        zpath = tmp_path / "mac.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr("__MACOSX/._slice1.dcm", b"appledouble")
            zf.writestr(".DS_Store", b"finder")
            zf.writestr("sub/.hidden_file", b"hidden")
            zf.writestr("sub/._slice1.dcm", b"appledouble2")
            zf.writestr("sub/slice1.dcm", b"\x00" * 128 + b"DICM")
        extracted = api._safe_extract(zpath, tmp_path / "out")
        assert [p.name for p in extracted] == ["slice1.dcm"]

    def test_safe_extract_enforces_max_zip_files(self, tmp_path, monkeypatch):
        monkeypatch.setattr(api, "MAX_ZIP_FILES", 2)
        zpath = tmp_path / "many.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr("a.dcm", b"1")
            zf.writestr("b.dcm", b"2")
            zf.writestr("c.dcm", b"3")
        with pytest.raises(api.InputError, match="maximum file limit"):
            api._safe_extract(zpath, tmp_path / "out")

    def test_safe_extract_enforces_max_zip_bytes_env_override(self, tmp_path, monkeypatch):
        monkeypatch.setenv("NPC_MAX_ZIP_BYTES", "100")
        zpath = tmp_path / "bomb.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr("a.dcm", b"x" * 60)
            zf.writestr("b.dcm", b"y" * 60)
        with pytest.raises(api.InputError, match="maximum uncompressed size"):
            api._safe_extract(zpath, tmp_path / "out")

    def test_expand_uses_unique_zip_idx_for_multiple_zips(self, tmp_path):
        z1 = tmp_path / "z1.zip"
        z2 = tmp_path / "z2.zip"
        with zipfile.ZipFile(z1, "w") as zf:
            pass  # empty zip -> len(files) stays 0
        with zipfile.ZipFile(z2, "w") as zf:
            zf.writestr("same.nii.gz", b"payload")
        z3 = tmp_path / "z3.zip"
        with zipfile.ZipFile(z3, "w") as zf:
            zf.writestr("same.nii.gz", b"payload2")

        scratch = tmp_path / "scratch"
        files = api._expand([z1, z2, z3], scratch)
        assert len(files) == 2
        assert files[0].parent.name == "zip_1"
        assert files[1].parent.name == "zip_2"
        assert files[0].read_bytes() == b"payload"
        assert files[1].read_bytes() == b"payload2"

    def test_validate_nifti_enforces_3d_scalar_volumes(self, tmp_path):
        good = _write_nifti(tmp_path / "good3d.nii.gz", shape=(4, 4, 3))
        api._validate_nifti(good)  # should pass

        # 2D image
        p2d = tmp_path / "img2d.nii.gz"
        sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8), dtype=np.float32)), str(p2d))
        with pytest.raises(api.InputError, match="not a 3D volume"):
            api._validate_nifti(p2d)

        # True 4D image (JoinSeries of 3D volumes -> dimension == 4)
        p4d = tmp_path / "img4d.nii.gz"
        v3 = sitk.GetImageFromArray(np.zeros((3, 4, 4), dtype=np.float32))
        sitk.WriteImage(sitk.JoinSeries([v3, v3]), str(p4d))
        with pytest.raises(api.InputError, match="not a 3D volume"):
            api._validate_nifti(p4d)

        # Singleton axis (4, 1, 4)
        singleton = _write_nifti(tmp_path / "singleton.nii.gz", shape=(4, 1, 4))
        with pytest.raises(api.InputError, match="not a 3D volume"):
            api._validate_nifti(singleton)

        # Multi-component vector volume
        vec = _write_nifti(tmp_path / "vec.nii.gz", shape=(4, 4, 3), vector=True)
        with pytest.raises(api.InputError, match="scalar volume"):
            api._validate_nifti(vec)

    def test_list_dicom_series_skips_corrupt_tags(self, tmp_path, monkeypatch):
        dcm1 = tmp_path / "a.dcm"
        dcm2 = tmp_path / "b.dcm"
        dcm1.write_bytes(b"\x00" * 128 + b"DICM")
        dcm2.write_bytes(b"\x00" * 128 + b"DICM")

        monkeypatch.setattr(sitk.ImageSeriesReader, "GetGDCMSeriesIDs", staticmethod(lambda d: ["uid_bad", "uid_ok"]))
        monkeypatch.setattr(
            sitk.ImageSeriesReader,
            "GetGDCMSeriesFileNames",
            staticmethod(lambda d, uid: [str(Path(d) / ("00000.dcm" if uid == "uid_bad" else "00001.dcm"))]),
        )

        def fake_tags(path):
            if Path(path).name == "00000.dcm":
                raise RuntimeError("corrupt DICOM tag")
            return {
                "description": "T2W_FS", "protocol": "T2_FS", "modality": "MR",
                "series_number": "1",
            }

        monkeypatch.setattr(api, "_dicom_tags", fake_tags)
        series = api.list_dicom_series([dcm1, dcm2], tmp_path / "scratch")
        assert len(series) == 1
        assert series[0].uid == "uid_ok"
        assert series[0].is_t2w_fs is True


# --------------------------------------------------------------------------------------------------
# 3. Model Forward-Pass, Device Selection & Resampling Fixes
# --------------------------------------------------------------------------------------------------
class TestModelForwardAndResampling:
    def test_pick_device_cuda_index_validation(self, monkeypatch):
        torch_stub = types.ModuleType("torch")
        torch_stub.device = lambda s: f"dev({s})"
        torch_stub.cuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
        torch_stub.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
        monkeypatch.setitem(sys.modules, "torch", torch_stub)

        assert api.pick_device("cuda:0") == "dev(cuda:0)"
        with pytest.raises(api.ModelUnavailableError, match="cuda:5"):
            api.pick_device("cuda:5")

        torch_stub.cuda.is_available = lambda: False
        with pytest.raises(api.ModelUnavailableError, match="CUDA was requested"):
            api.pick_device("cuda:0")

    def test_load_real_model_preserves_mode_minus_1_and_weights_only_fallback(self, tmp_path, monkeypatch):
        ckpt = tmp_path / "model.pt"
        ckpt.write_bytes(b"ckpt")

        load_calls = []

        class _FakeNet:
            def __init__(self):
                self._mode = 0
                self.mode_history = []
                self.grad_enabled = True

            def set_mode(self, m):
                self._mode = m
                self.mode_history.append(m)

            def load_state_dict(self, state, strict=False):
                return types.SimpleNamespace(missing_keys=[])

            def requires_grad_(self, flag):
                self.grad_enabled = flag

        fake_net = _FakeNet()

        def fake_torch_load(path, map_location="cpu", **kwargs):
            load_calls.append(kwargs.get("weights_only"))
            if kwargs.get("weights_only") is True:
                raise RuntimeError("legacy pickle class unsupported under weights_only")
            return {"state_dict": {"w": 1}}

        torch_stub = types.ModuleType("torch")
        torch_stub.load = fake_torch_load
        monkeypatch.setitem(sys.modules, "torch", torch_stub)

        rai_mod = types.ModuleType("rAIdiologist.config.network.rAIdiologist")
        rai_mod.create_rAIdiologist_v5_1 = lambda rai_dual_crop_inference=False: fake_net
        monkeypatch.setitem(sys.modules, "rAIdiologist", types.ModuleType("rAIdiologist"))
        monkeypatch.setitem(sys.modules, "rAIdiologist.config", types.ModuleType("rAIdiologist.config"))
        monkeypatch.setitem(sys.modules, "rAIdiologist.config.network", types.ModuleType("rAIdiologist.config.network"))
        monkeypatch.setitem(sys.modules, "rAIdiologist.config.network.rAIdiologist", rai_mod)

        net = api._load_real_model(ckpt)
        assert load_calls == [True, False]
        assert net._mode == -1
        assert net.mode_history == [3, -1]
        assert net.grad_enabled is False

    def test_mps_not_implemented_falls_back_to_cpu(self, tmp_path, fake_models_dir, monkeypatch):
        nii = _write_nifti(tmp_path / "in.nii.gz", shape=(8, 8, 4), fill=2.0)
        ckpt = tmp_path / "rai.pt"
        ckpt.write_bytes(b"ckpt")

        class _DummyTensor:
            def __init__(self, arr):
                self._arr = arr
                self.shape = arr.shape

            def abs(self):
                return self

            def sum(self, dim=None):
                return self

            def __eq__(self, other):
                return self

            def all(self):
                return False

            def to(self, dev):
                return self

            def cpu(self):
                return self

            def detach(self):
                return self

            def float(self):
                return self

            def reshape(self, *s):
                return self

            def numel(self):
                return 3

            def numpy(self):
                return self._arr

            def __getitem__(self, item):
                if isinstance(item, int):
                    return float(self._arr.reshape(-1)[item])
                return _DummyTensor(self._arr[item])

        class _FakeDevice:
            def __init__(self, t):
                self.type = t
            def __str__(self):
                return self.type

        torch_stub = types.ModuleType("torch")
        torch_stub.device = _FakeDevice
        torch_stub.sigmoid = lambda x: 0.75
        torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
        torch_stub.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True))
        monkeypatch.setitem(sys.modules, "torch", torch_stub)

        class _Net:
            _grid_size = (8, 8)
            def _dual_view_inference_enabled(self):
                return False

        monkeypatch.setattr(api, "load_model", lambda dev, ckpt, dual: _Net())
        monkeypatch.setattr(api, "_real_preprocess", lambda *a, **k: (nii, None, False))
        monkeypatch.setattr(
            api,
            "_prepare_tensor",
            lambda n, s: (_DummyTensor(np.ones((1, 1, 8, 8, 4), np.float32)), None, None),
        )

        forward_devices = []

        def fake_forward(net, tensor, with_attention):
            forward_devices.append(len(forward_devices))
            if len(forward_devices) == 1:
                raise NotImplementedError("aten::foo not implemented for MPS")
            return _DummyTensor(np.array([[1.0, 0.5, 0.9]], np.float32)), None

        monkeypatch.setattr(api, "_forward", fake_forward)
        res = api._score_case(
            "nifti", [nii], normalize=False, localize=False, with_attention=False, device="mps",
            checkpoint=ckpt, models_dir=fake_models_dir, case_name="c1", series_uid=None,
            progress=lambda f, m: None, use_cache=False,
        )
        assert res.device == "cpu"
        assert any("MPS failed" in w for w in res.warnings)

    def test_resample_segmentation_to_reference_preserves_full_uncropped_mask(self, tmp_path):
        ref_arr = np.zeros((10, 20, 20), dtype=np.float32)
        ref = sitk.GetImageFromArray(ref_arr)
        ref.SetSpacing((1.0, 1.0, 2.0))

        seg_arr = np.zeros((10, 20, 20), dtype=np.uint8)
        seg_arr[0, 1:4, 1:4] = 1     # voxel in slice 0 (outside dropped network grid)
        seg_arr[9, 16:19, 16:19] = 1 # voxel near opposite corner
        seg_img = sitk.GetImageFromArray(seg_arr)
        seg_img.CopyInformation(ref)
        seg_path = tmp_path / "full_seg.nii.gz"
        sitk.WriteImage(seg_img, str(seg_path))

        out = api.resample_segmentation_to_reference(seg_path, ref)
        out_arr = sitk.GetArrayFromImage(out)
        assert out.GetSize() == ref.GetSize()
        assert set(np.unique(out_arr)).issubset({0, 1})
        assert np.array_equal(out_arr, seg_arr)

    def test_lstm_rater_and_solver_source_fixes(self):
        lstm_src = (REPO_ROOT / "discrimination_module/rAIdiologist/config/network/lstm_rater.py").read_text(encoding="utf-8")
        assert "if int(self._mode) in (-1, 1, 2, 3, 4, 5):" in lstm_src
        assert "top_idx = max(2, int(top))" in lstm_src
        assert "if float(pred_max) > 0" in lstm_src
        assert "if float(conf_max) > 0" in lstm_src

        solver_src = (REPO_ROOT / "discrimination_module/rAIdiologist/solvers/rAIdiologistSolver.py").read_text(encoding="utf-8")
        assert "conf_list.append(out[..., 1].item())" in solver_src
        assert "rnn_logit_list.append(out[..., 2].item())" in solver_src
        assert "data['RNN_Logit_0'] = rnn_logit_list" in solver_src


# --------------------------------------------------------------------------------------------------
# 4. Caching & Temp Lifecycle Safety
# --------------------------------------------------------------------------------------------------
class TestCacheAndTempLifecycle:
    def test_copy_result_deep_copies_normalized_image_and_dicom_tags(self):
        norm_img = sitk.GetImageFromArray(np.ones((4, 4, 4), dtype=np.float32))
        seg_img = sitk.GetImageFromArray(np.ones((4, 4, 4), dtype=np.uint8))
        res = api.InferenceResult(
            case_id="c1", score=0.7, decision=True, device="cpu", input_kind="dicom",
            normalized=True, raw_outputs=[0.8, 0.5, 0.7], elapsed_s=0.1, input_hash="h",
            dual_crop=False, dicom_tags={"PatientID": "P1"}, normalized_image=norm_img,
            segmentation_image=seg_img,
        )
        copied = api._copy_result(res)
        copied.dicom_tags["PatientID"] = "MUTATED"
        copied.normalized_image.SetOrigin((99.0, 99.0, 99.0))
        assert res.dicom_tags["PatientID"] == "P1"
        assert res.normalized_image.GetOrigin() != (99.0, 99.0, 99.0)

    def test_temp_dir_prefixes_and_cleanup_respects_active_pid_and_age(self, tmp_path, monkeypatch):
        assert "npc_report_" in api.TEMP_DIR_PREFIXES
        assert "npc_segzip_" in api.TEMP_DIR_PREFIXES

        monkeypatch.setattr(api.tempfile, "gettempdir", lambda: str(tmp_path))
        alive_dir = tmp_path / "npc_ui_alive"
        dead_dir = tmp_path / "npc_report_dead"
        young_dir = tmp_path / "npc_segzip_young"
        for d in (alive_dir, dead_dir, young_dir):
            d.mkdir()
        (alive_dir / api._PID_MARKER).write_text(str(os.getpid()), encoding="utf-8")
        (dead_dir / api._PID_MARKER).write_text("99999999", encoding="utf-8")
        # Make alive & dead older than min_age_seconds=100, keep young_dir fresh
        old_ts = time.time() - 300
        os.utime(alive_dir, (old_ts, old_ts))
        os.utime(dead_dir, (old_ts, old_ts))

        monkeypatch.setattr(api, "_is_pid_alive", lambda pid: pid == os.getpid())
        removed = api.cleanup_temp_dirs(min_age_seconds=100.0, respect_active_pids=True)
        assert removed == 1
        assert alive_dir.exists()
        assert young_dir.exists()
        assert not dead_dir.exists()

        # Zero-arg backward-compatible call ignores min_age, still skips live PID
        removed2 = api.cleanup_temp_dirs()
        assert removed2 == 1
        assert not young_dir.exists()
        assert alive_dir.exists()

        # respect_active_pids=False removes alive_dir too
        assert api.cleanup_temp_dirs(respect_active_pids=False) == 1
        assert not alive_dir.exists()

    def test_cache_results_false_does_not_populate_in_memory_cache(self, tmp_path, fake_models_dir, monkeypatch):
        nii = _write_nifti(tmp_path / "in.nii.gz", shape=(8, 8, 4), fill=2.0)
        ckpt = tmp_path / "rai.pt"
        ckpt.write_bytes(b"ckpt")
        api.clear_all_caches()

        set_calls = []
        monkeypatch.setattr(api, "_set_inference_cache", lambda k, r: set_calls.append(k))
        monkeypatch.setattr(api, "pick_device", lambda pref="auto": types.SimpleNamespace(type="cpu"))
        monkeypatch.setattr(api, "_real_preprocess", lambda *a, **k: (nii, None, False))
        monkeypatch.setattr(api, "load_model", lambda dev, c, d: object())

        class _DummyTensor:
            def __init__(self, arr):
                self._arr = arr
                self.shape = arr.shape
            def abs(self): return self
            def sum(self, dim=None): return self
            def __eq__(self, other): return self
            def all(self): return False
            def to(self, dev): return self
            def cpu(self): return self
            def numpy(self): return self._arr

        monkeypatch.setattr(api, "_prepare_tensor", lambda n, s: (_DummyTensor(np.ones((1, 1, 8, 8, 4), np.float32)), None, None))
        monkeypatch.setattr(api, "_forward", lambda net, t, w: (object(), None))
        monkeypatch.setattr(api, "_parse_scores", lambda out: (0.6, [0.4, 0.5, 0.3]))

        torch_stub = types.ModuleType("torch")
        monkeypatch.setitem(sys.modules, "torch", torch_stub)

        res = api._score_case(
            "nifti", [nii], normalize=False, localize=False, with_attention=False, device="cpu",
            checkpoint=ckpt, models_dir=fake_models_dir, case_name="c1", series_uid=None,
            progress=lambda f, m: None, use_cache=True, cache_results=False,
        )
        assert res.score == 0.6
        assert set_calls == []

    def test_dicom_cache_key_normalizes_normalize_flag(self, tmp_path, fake_models_dir, monkeypatch):
        dcm = tmp_path / "slice.dcm"
        dcm.write_bytes(b"\x00" * 128 + b"DICM")
        ckpt = tmp_path / "rai.pt"
        ckpt.write_bytes(b"ckpt")

        monkeypatch.setattr(api, "pick_device", lambda pref="auto": "cpu")
        monkeypatch.setattr(api, "list_dicom_series", lambda f, s: [api.DicomSeries("u1", "T2", "MR", "1", 1, [dcm], True)])
        monkeypatch.setattr(api, "_read_dicom_series", lambda f: sitk.GetImageFromArray(np.zeros((3, 4, 4), np.float32)))
        monkeypatch.setattr(api, "_dicom_tags", lambda f: {"PatientID": "P1"})
        monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))

        seen_keys = []
        monkeypatch.setattr(api, "_get_inference_cache", lambda k: seen_keys.append(k) or None)
        monkeypatch.setattr(api, "_real_preprocess", lambda *a, **k: (_ for _ in ()).throw(api.ModelUnavailableError("stop")))

        for norm_flag in (False, True):
            with pytest.raises(api.ModelUnavailableError):
                api._score_case(
                    "dicom", [dcm], normalize=norm_flag, localize=False, with_attention=False,
                    device="cpu", checkpoint=ckpt, models_dir=fake_models_dir, case_name=None,
                    series_uid=None, progress=lambda f, m: None, use_cache=True, cache_results=True,
                )
        assert len(seen_keys) == 2
        assert seen_keys[0] == seen_keys[1]


# --------------------------------------------------------------------------------------------------
# 5 & 6. data_preparation.py & localisation_module fixes
# --------------------------------------------------------------------------------------------------
class TestDataPreparationAndLocalisation:
    def test_data_preparation_help_exits_0(self):
        out = subprocess.run(
            [sys.executable, "data_preparation.py", "--help"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=False,
        )
        assert out.returncode == 0, out.stderr
        assert "--input-dir" in out.stdout
        assert "--mnts-graph" in out.stdout

    def test_preprocess_imports_warnings_and_uses_list_argv(self, tmp_path, monkeypatch):
        monkeypatch.syspath_prepend(str(REPO_ROOT / "localisation_module"))
        captured = {}
        mnts_mod = types.ModuleType("mnts")
        mnts_mod.filters = types.SimpleNamespace(MNTSFilterGraph=types.SimpleNamespace(CreateGraphFromYAML=lambda p: object()))
        mnts_scripts = types.ModuleType("mnts.scripts")
        mnts_norm = types.ModuleType("mnts.scripts.normalization")
        mnts_norm.run_graph_train = lambda *a, **k: None
        mnts_norm.run_graph_inference = lambda argv: captured.setdefault("argv", argv)
        monkeypatch.setitem(sys.modules, "mnts", mnts_mod)
        monkeypatch.setitem(sys.modules, "mnts.scripts", mnts_scripts)
        monkeypatch.setitem(sys.modules, "mnts.scripts.normalization", mnts_norm)

        sys.modules.pop("loctexthist.utils.preprocess", None)
        preprocess = importlib.import_module("loctexthist.utils.preprocess")

        graph = tmp_path / "graph.yaml"
        graph.write_text("{}", encoding="utf-8")
        state_dir = tmp_path / "state dir"
        state_dir.mkdir()
        (state_dir / "s.bin").write_bytes(b"1")
        in_dir = tmp_path / "in dir"
        in_dir.mkdir()
        _write_nifti(in_dir / "case.nii.gz")
        out_dir = tmp_path / "out dir"

        p = preprocess.NPCSegmentPreprocesser(graph, state_dir)
        # output_dir setter triggers warnings.warn when directory does not yet exist
        with pytest.warns(UserWarning):
            p.output_dir = out_dir
        p.input_dir = in_dir
        p.exec()
        assert isinstance(captured["argv"], list)
        assert str(in_dir) in captured["argv"]
        assert str(out_dir) in captured["argv"]
        assert str(state_dir) in captured["argv"]

    def test_localisation_cli_and_progress_manager_fixes(self, tmp_path, monkeypatch):
        monkeypatch.syspath_prepend(str(REPO_ROOT / "localisation_module"))

        # Stub pytorch_med_imaging so loctexthist.utils.img_proc / loctexthist.config can be imported without torch
        pmi = types.ModuleType("pytorch_med_imaging")
        pmi_utils = types.ModuleType("pytorch_med_imaging.utils")
        pmi_post = types.ModuleType("pytorch_med_imaging.utils.post_proc_segment")
        pmi_post.edge_smoothing = lambda im, r: im
        pmi_post.keep_n_largest_connected_body = lambda im, n: im
        pmi_post.remove_small_island_2d = lambda im, a: im
        monkeypatch.setitem(sys.modules, "pytorch_med_imaging", pmi)
        monkeypatch.setitem(sys.modules, "pytorch_med_imaging.utils", pmi_utils)
        monkeypatch.setitem(sys.modules, "pytorch_med_imaging.utils.post_proc_segment", pmi_post)

        pmi_solvers = types.ModuleType("pytorch_med_imaging.solvers")
        pmi_solvers.SegmentationSolver = object
        pmi_solvers.SegmentationSolverCFG = type("SegmentationSolverCFG", (), {})
        pmi_inf = types.ModuleType("pytorch_med_imaging.inferencers")
        pmi_inf.SegmentationInferencer = object
        pmi_ctrl = types.ModuleType("pytorch_med_imaging.controller")
        pmi_ctrl.PMIController = object
        pmi_ctrl.PMIControllerCFG = type("PMIControllerCFG", (), {})
        pmi_dl = types.ModuleType("pytorch_med_imaging.pmi_data_loader")
        pmi_dl.PMIImageDataLoader = object
        pmi_dl.PMIImageDataLoaderCFG = lambda **kw: types.SimpleNamespace(**kw)
        pmi_comp = types.ModuleType("pytorch_med_imaging.pmi_data_loader.computations")
        pmi_qc = types.ModuleType("pytorch_med_imaging.pmi_data_loader.computations.queue_callback")
        pmi_qc.loc_text_hist = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, "pytorch_med_imaging.solvers", pmi_solvers)
        monkeypatch.setitem(sys.modules, "pytorch_med_imaging.inferencers", pmi_inf)
        monkeypatch.setitem(sys.modules, "pytorch_med_imaging.controller", pmi_ctrl)
        monkeypatch.setitem(sys.modules, "pytorch_med_imaging.pmi_data_loader", pmi_dl)
        monkeypatch.setitem(sys.modules, "pytorch_med_imaging.pmi_data_loader.computations", pmi_comp)
        monkeypatch.setitem(sys.modules, "pytorch_med_imaging.pmi_data_loader.computations.queue_callback", pmi_qc)

        torch_stub = types.ModuleType("torch")
        torch_nn_stub = types.ModuleType("torch.nn")
        torch_nn_stub.CrossEntropyLoss = lambda *a, **k: None
        torch_stub.nn = torch_nn_stub
        torch_stub.as_tensor = lambda x: x
        monkeypatch.setitem(sys.modules, "torch", torch_stub)
        monkeypatch.setitem(sys.modules, "torch.nn", torch_nn_stub)

        loctexthist_net = types.ModuleType("loctexthist.config.network")
        loctexthist_net.UNetLocTexHistDeeper = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, "loctexthist.config.network", loctexthist_net)

        if importlib.util.find_spec("mnts") is None:
            import logging as _logging
            import re as _re

            mnts_pkg = types.ModuleType("mnts")
            mnts_utils = types.ModuleType("mnts.utils")
            def _fake_get_unique_ids(names, pat=r"[A-Za-z]*\d+", return_dict=False):
                by_id = {}
                for n in names:
                    p = Path(n)
                    m = _re.search(pat, p.name)
                    if m:
                        by_id.setdefault(m.group(0), []).append(p)
                return by_id if return_dict else sorted(by_id.keys())

            mnts_utils.get_unique_IDs = _fake_get_unique_ids
            mnts_utils.get_fnames_by_IDs = lambda names, ids, pat=r"[A-Za-z]*\d+": [
                n for n in names if any(str(i) in str(n) for i in ids)
            ]
            mnts_logger_mod = types.ModuleType("mnts.mnts_logger")

            class _FakeMNTSLogger:
                def __init__(self, *a, **k):
                    self._log = _logging.getLogger("fake_mnts")

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def __getattr__(self, name):
                    return getattr(self._log, name)

            mnts_logger_mod.MNTSLogger = _FakeMNTSLogger
            mnts_filters = types.ModuleType("mnts.filters")
            mnts_filters.MNTSFilterGraph = object
            mnts_scripts = types.ModuleType("mnts.scripts")
            mnts_norm = types.ModuleType("mnts.scripts.normalization")
            mnts_norm.run_graph_inference = lambda argv: None
            monkeypatch.setitem(sys.modules, "mnts", mnts_pkg)
            monkeypatch.setitem(sys.modules, "mnts.utils", mnts_utils)
            monkeypatch.setitem(sys.modules, "mnts.mnts_logger", mnts_logger_mod)
            monkeypatch.setitem(sys.modules, "mnts.filters", mnts_filters)
            monkeypatch.setitem(sys.modules, "mnts.scripts", mnts_scripts)
            monkeypatch.setitem(sys.modules, "mnts.scripts.normalization", mnts_norm)

        sys.modules.pop("loctexthist.cli.progress_manager", None)
        sys.modules.pop("loctexthist.utils.img_proc", None)
        sys.modules.pop("loctexthist.cli.cli_inference", None)

        pm = importlib.import_module("loctexthist.cli.progress_manager")
        assert pm.ProgressStateManager.STEP_OUTPUT_DIRS["segmentation_growth_completed"] == "Growth_output"

        img_proc = importlib.import_module("loctexthist.utils.img_proc")
        cli_loc = importlib.import_module("loctexthist.cli.cli_inference")

        # No duplicate --debug option in Click params
        debug_params = [p for p in cli_loc.main.params if p.name == "debug"]
        assert len(debug_params) == 1

        # create_temp_dir_for_inference: single bare ID & blank lines in .txt
        in_dir = tmp_path / "niis"
        in_dir.mkdir()
        _write_nifti(in_dir / "NPC001.nii.gz")
        _write_nifti(in_dir / "NPC002.nii.gz")

        td_bare = cli_loc.create_temp_dir_for_inference("NPC001", r"^[a-zA-Z]{0,5}[0-9]+", in_dir)
        try:
            assert [p.name for p in Path(td_bare.name).iterdir()] == ["NPC001.nii.gz"]
        finally:
            td_bare.cleanup()

        id_txt = tmp_path / "ids.txt"
        id_txt.write_text("NPC001\n\n  \nNPC002\n", encoding="utf-8")
        td_txt = cli_loc.create_temp_dir_for_inference(id_txt, r"^[a-zA-Z]{0,5}[0-9]+", in_dir)
        try:
            assert sorted(p.name for p in Path(td_txt.name).iterdir()) == ["NPC001.nii.gz", "NPC002.nii.gz"]
        finally:
            td_txt.cleanup()

        # img_proc: grow_segmentation single file & resample_pairs nearest-neighbour without creating CWD pipeline.log
        cwd_dir = tmp_path / "cwd"
        cwd_dir.mkdir()
        monkeypatch.chdir(cwd_dir)

        seg_file = _write_nifti(tmp_path / "seg_one.nii.gz", shape=(12, 12, 6), pixel_id=sitk.sitkUInt8, fill=0.0)
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(seg_file)))
        arr[3, 6, 6] = 1
        img = sitk.GetImageFromArray(arr)
        sitk.WriteImage(img, str(seg_file))
        img_proc.grow_segmentation(seg_file)
        grown = sitk.GetArrayFromImage(sitk.ReadImage(str(seg_file)))
        assert grown.sum() > 1

        # resample_pairs preserves binary labels via nearest-neighbour
        src_dir = tmp_path / "src_seg"
        tar_dir = tmp_path / "tar_img"
        res_dir = tmp_path / "res_seg"
        src_dir.mkdir(); tar_dir.mkdir()
        src_arr = np.zeros((4, 8, 8), dtype=np.uint8)
        src_arr[1:3, 2:6, 2:6] = 1
        src_im = sitk.GetImageFromArray(src_arr)
        src_im.SetSpacing((2.0, 2.0, 2.0))
        sitk.WriteImage(src_im, str(src_dir / "NPC001.nii.gz"))

        tar_im = sitk.GetImageFromArray(np.zeros((8, 16, 16), dtype=np.float32))
        tar_im.SetSpacing((1.0, 1.0, 1.0))
        sitk.WriteImage(tar_im, str(tar_dir / "NPC001.nii.gz"))

        img_proc.resample_pairs(src_dir, tar_dir, res_dir)
        out_im = sitk.ReadImage(str(res_dir / "NPC001.nii.gz"))
        assert out_im.GetSize() == (16, 16, 8)
        assert set(np.unique(sitk.GetArrayFromImage(out_im))).issubset({0, 1})
        assert not (cwd_dir / "pipeline.log").exists()

        # Check cli_inference.py uses id_file or id_list for probmap temp dir & restores Growth_output
        loc_cli_src = (REPO_ROOT / "localisation_module/loctexthist/cli/cli_inference.py").read_text(encoding="utf-8")
        assert "create_temp_dir_for_inference(id_file or id_list, id_globber, source_probmap_dir)" in loc_cli_src
        assert 'progress_manager.intermediate_dir / "Growth_output"' in loc_cli_src


class TestShiftedDualCropApproach1a:
    def test_forward_approach_1a_keeps_unshifted_score_and_fuses_shifted_playbacks(self, monkeypatch):
        class _NoGrad:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        torch_stub = types.ModuleType("torch")
        torch_stub.no_grad = _NoGrad
        monkeypatch.setitem(sys.modules, "torch", torch_stub)

        shift_calls = []

        class _FakeAttnCls:
            @staticmethod
            def shift_inplane_replicate(x, dy, dx):
                shift_calls.append((dy, dx))
                return ("shifted", dy, dx, x)

        lstm_mod = types.ModuleType("rAIdiologist.config.network.lstm_rater")
        lstm_mod.TransformerEncoderLayerWithAttn = _FakeAttnCls
        monkeypatch.setitem(sys.modules, "rAIdiologist", types.ModuleType("rAIdiologist"))
        monkeypatch.setitem(sys.modules, "rAIdiologist.config", types.ModuleType("rAIdiologist.config"))
        monkeypatch.setitem(sys.modules, "rAIdiologist.config.network", types.ModuleType("rAIdiologist.config.network"))
        monkeypatch.setitem(sys.modules, "rAIdiologist.config.network.lstm_rater", lstm_mod)

        captured_fusion = {}

        def fake_shifted_attn(pbs_and_shifts, in_tensor, grid, cnn_stride=32):
            captured_fusion["pbs_and_shifts"] = pbs_and_shifts
            captured_fusion["grid"] = grid
            captured_fusion["cnn_stride"] = cnn_stride
            return np.full((2, 8, 8, 4), 500, dtype=np.int16)

        monkeypatch.setattr(api, "_shifted_attention_volume", fake_shifted_attn)

        class _FakeNet:
            _grid_size = (8, 8)
            _dual_crop_mode = "shifted_16px"

            def __init__(self):
                self.RECORD_ON = False
                self.calls = []
                self._pb = []

            def clean_playback(self):
                self._pb.clear()

            def get_playback(self):
                return list(self._pb)

            def __call__(self, x):
                self.calls.append((x, self.RECORD_ON))
                if self.RECORD_ON:
                    self._pb.append(("pb_for", x))
                    return "shifted_out_ignored"
                return "unshifted_exact_out"

        class _Tensor:
            shape = (1, 1, 320, 320, 5)

        net = _FakeNet()
        tensor = _Tensor()
        out, attn = api._forward(net, tensor, with_attention=True)

        assert out == "unshifted_exact_out"
        assert len(net.calls) == 3
        assert net.calls[0] == (tensor, False)
        assert net.calls[1][1] is True and net.calls[2][1] is True
        assert shift_calls == [(-16, -16), (16, 16)]
        assert [s for _, s in captured_fusion["pbs_and_shifts"]] == [(-16, -16), (16, 16)]
        assert captured_fusion["cnn_stride"] == 32
        assert captured_fusion["grid"] == {"h": 8, "w": 8, "s": 4, "views": 1}
        assert attn.shape == (2, 8, 8, 4)
        assert net.RECORD_ON is False

    def test_merge_lr_attention_flips_axis1_averages_and_rescales(self):
        # (L=2, H=4, W=3, S=2): ori has peak at h=0, mir has peak at h=3 (which flips back to h=0!)
        ori = np.zeros((2, 4, 3, 2), dtype=np.int16)
        mir = np.zeros((2, 4, 3, 2), dtype=np.int16)
        ori[:, 0, 1, 0] = 800
        mir[:, 3, 1, 0] = 600  # flipped back -> h=0
        ori[:, 1, 2, 1] = 200
        merged = api._merge_lr_attention(ori, mir)
        assert merged.dtype == np.int16
        assert merged.shape == (2, 4, 3, 2)
        # h=0 average is 700 -> rescaled to 1000; h=1 average is 100 -> rescaled to round(100/700*1000)=143
        assert int(merged[0, 0, 1, 0]) == 1000
        assert int(merged[0, 1, 2, 1]) == 143
        assert int(merged[0, 3, 1, 0]) == 0
        # All-zero guard
        zeros = api._merge_lr_attention(np.zeros((2, 4, 3, 2), dtype=np.int16), np.zeros((2, 4, 3, 2), dtype=np.int16))
        assert zeros.dtype == np.int16 and int(zeros.max()) == 0

    def test_forward_lr_merge_original_and_d1(self, monkeypatch):
        """Verify lr_merge=True works for both Original (2 passes) and D1 (2 score + 4 shifted passes)."""
        class _FakeTensor:
            def __init__(self, is_mir=False):
                self.shape = (1, 1, 320, 320, 3)
                self.is_mir = is_mir

        class _FakeTorch:
            class _NoGrad:
                def __enter__(self):
                    return None
                def __exit__(self, *args):
                    return False

            @staticmethod
            def no_grad():
                return _FakeTorch._NoGrad()

            @staticmethod
            def flip(x, dims):
                assert dims == [2]
                return _FakeTensor(is_mir=True)

        monkeypatch.setitem(sys.modules, "torch", _FakeTorch)

        shift_calls = []

        class _FakeAttnCls:
            @staticmethod
            def shift_inplane_replicate(x, dy, dx):
                shift_calls.append((x.is_mir, dy, dx))
                return ("shifted", dy, dx, x)

        lstm_mod = types.ModuleType("rAIdiologist.config.network.lstm_rater")
        lstm_mod.TransformerEncoderLayerWithAttn = _FakeAttnCls
        monkeypatch.setitem(sys.modules, "rAIdiologist", types.ModuleType("rAIdiologist"))
        monkeypatch.setitem(sys.modules, "rAIdiologist.config", types.ModuleType("rAIdiologist.config"))
        monkeypatch.setitem(sys.modules, "rAIdiologist.config.network", types.ModuleType("rAIdiologist.config.network"))
        monkeypatch.setitem(sys.modules, "rAIdiologist.config.network.lstm_rater", lstm_mod)

        def _make_attn(is_mir):
            a = np.zeros((2, 4, 3, 2), dtype=np.int16)
            if is_mir:
                a[:, 3, 1, 0] = 1000  # aligns to h=0 after flip-back
            else:
                a[:, 0, 1, 0] = 1000
            return a

        monkeypatch.setattr(api, "_attention_volume", lambda pb, in_t, grid: _make_attn(bool(in_t.is_mir)))
        monkeypatch.setattr(
            api,
            "_shifted_attention_volume",
            lambda pbs, in_t, grid, cnn_stride=32: _make_attn(bool(in_t.is_mir)),
        )

        class _FakeNet:
            _grid_size = (8, 8)

            def __init__(self, mode):
                self._dual_crop_mode = mode
                self.RECORD_ON = False
                self.calls = []
                self._pb = []

            def clean_playback(self):
                self._pb.clear()

            def get_playback(self):
                return list(self._pb)

            def __call__(self, x):
                self.calls.append((x, self.RECORD_ON))
                if self.RECORD_ON:
                    self._pb.append(("pb", x))
                is_mir = getattr(x, "is_mir", False)
                return np.array([3.0, 0.4, 2.0]) if is_mir else np.array([1.0, 0.2, 0.0])

        # 1. Original + lr_merge=True (2 passes total)
        net_ori = _FakeNet("off")
        out_ori, attn_ori = api._forward(net_ori, _FakeTensor(), with_attention=True, lr_merge=True)
        assert len(net_ori.calls) == 2
        assert np.allclose(out_ori, np.array([2.0, 0.3, 1.0]))
        assert int(attn_ori[0, 0, 1, 0]) == 1000
        assert int(attn_ori[0, 3, 1, 0]) == 0

        # 2. D1 + lr_merge=True (2 unshifted score passes + 4 shifted Exact-RF passes = 6 passes total)
        shift_calls.clear()
        net_d1 = _FakeNet("shifted_16px")
        out_d1, attn_d1 = api._forward(net_d1, _FakeTensor(), with_attention=True, lr_merge=True)
        assert len(net_d1.calls) == 6
        assert len(shift_calls) == 4
        # Unshifted score passes match Original + lr_merge identically (Approach 1a zero shift drift!)
        assert np.allclose(out_d1, out_ori)
        assert int(attn_d1[0, 0, 1, 0]) == 1000
        assert int(attn_d1[0, 3, 1, 0]) == 0

        # 3. with_attention=False + lr_merge=True on D1 runs only the 2 score passes
        shift_calls.clear()
        net_d1_noattn = _FakeNet("shifted_16px")
        out_noattn, attn_noattn = api._forward(net_d1_noattn, _FakeTensor(), with_attention=False, lr_merge=True)
        assert len(net_d1_noattn.calls) == 2
        assert len(shift_calls) == 0
        assert attn_noattn is None
        assert np.allclose(out_noattn, out_ori)


