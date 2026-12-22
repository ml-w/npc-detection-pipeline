"""Unit tests for ui/pacs_series_server.py."""
from __future__ import annotations

import base64
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_DIR = REPO_ROOT / "ui"
for p in (str(REPO_ROOT), str(UI_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from attention_render import axial_view  # noqa: E402
import pacs_series_server as pss  # noqa: E402


@dataclass
class _DummyResult:
    case_id: str
    volume: np.ndarray
    attention: Optional[np.ndarray] = None
    segmentation: Optional[np.ndarray] = None


@pytest.fixture(autouse=True)
def _clean_store():
    pss.clear_pacs_store()
    yield
    pss.clear_pacs_store()


def _disable_media_storage(monkeypatch) -> None:
    monkeypatch.setattr(pss, "_resolve_media_storage", lambda: None)
    try:
        from streamlit.web.server.media_file_handler import MediaFileHandler
    except ImportError:
        return
    monkeypatch.setattr(MediaFileHandler, "_storage", None, raising=False)


def _attach_media_storage(monkeypatch, storage) -> None:
    try:
        from streamlit.web.server.media_file_handler import MediaFileHandler
    except ImportError:
        monkeypatch.setattr(pss, "_resolve_media_storage", lambda: storage)
        return
    monkeypatch.setattr(MediaFileHandler, "_storage", storage, raising=False)


def _make_sample_result(
    shape: tuple[int, int, int] = (16, 12, 6),
    n_layers: int = 3,
    *,
    case_id: str = "case-01",
    with_attn: bool = True,
    with_seg: bool = True,
) -> _DummyResult:
    rng = np.random.default_rng(42)
    vol = rng.uniform(10.0, 210.0, size=shape).astype(np.float32)
    vol[0, 0, 0] = 0.0
    vol[-1, -1, -1] = 250.0

    attn = None
    if with_attn:
        attn = rng.integers(0, 1000, size=(n_layers, *shape), dtype=np.int16)
        attn[:, 0, 0, 0] = 0
        attn[:, -1, -1, -1] = 1000

    seg = None
    if with_seg:
        seg = np.zeros(shape, dtype=np.uint8)
        z_lo = min(2, shape[2] - 1)
        z_hi = min(4, shape[2] - 1)
        seg[2:5, 3:6, z_lo] = 1
        seg[2:7, 3:8, z_hi] = 1  # peak tumour slice = z_hi (4 when S >= 5)

    return _DummyResult(
        case_id=case_id,
        volume=vol,
        attention=attn,
        segmentation=seg,
    )


class TestParsePacsFilename:
    @pytest.mark.parametrize(
        "filename,expected",
        [
            ("npc_pacs__case-123_abc__mri__0.bin", ("case-123_abc", "mri", 0)),
            ("npc_pacs__case_1__attn_mean__12.bin", ("case_1", "attn_mean", 12)),
            ("npc_pacs__case_1__attn_max__3.bin", ("case_1", "attn_max", 3)),
            ("npc_pacs__case_1__attn_head_0__5.bin", ("case_1", "attn_head_0", 5)),
            ("npc_pacs__case_1__attn_head_11__24.bin", ("case_1", "attn_head_11", 24)),
            ("npc_pacs__case_1__seg__7.bin", ("case_1", "seg", 7)),
        ],
    )
    def test_valid_filenames(self, filename, expected):
        assert pss.parse_pacs_filename(filename) == expected

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "deadbeef1234.png",
            "other_prefix__case__mri__0.bin",
            "npc_pacs__case__mri__0.png",
            "npc_pacs__case__mri__0",
            "npc_pacs__case__mri.bin",
            "npc_pacs__case__extra__mri__0.bin",
            "npc_pacs__case__mri__-1.bin",
            "npc_pacs__case__mri__abc.bin",
            "npc_pacs__case__attn_head___0.bin",
            "npc_pacs__case__attn_head_-1__0.bin",
            "npc_pacs__case__unknown__0.bin",
            "npc_pacs__case/slash__mri__0.bin",
            "../npc_pacs__case__mri__0.bin",
            None,
            123,
        ],
    )
    def test_invalid_filenames(self, bad):
        assert pss.parse_pacs_filename(bad) is None


class TestLazyEvaluation:
    def test_lazy_http_does_not_compute_attention_upfront(self, monkeypatch):
        pytest.importorskip("streamlit")
        from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage

        storage = MemoryMediaFileStorage("/media")
        _attach_media_storage(monkeypatch, storage)

        res = _make_sample_result(n_layers=4)
        manifest = pss.register_pacs_case("rid_lazy", res)
        assert manifest["transport"] == "lazy_http"
        assert manifest["inlineFallback"] is None

        entry = pss._CASES[manifest["caseKey"]]
        assert entry._attn_cache == {}
        assert entry._slice_cache == {}

        # Requesting a single MRI slice does not touch any attention map
        pss.get_pacs_slice_bytes(manifest["caseKey"], "mri", 0)
        assert entry._attn_cache == {}

        # Requesting attn_head_2 computes ONLY attn_head_2
        pss.get_pacs_slice_bytes(manifest["caseKey"], "attn_head_2", 1)
        assert set(entry._attn_cache.keys()) == {"attn_head_2"}

        # Requesting attn_max computes attn_max without computing attn_mean or other heads
        pss.get_pacs_slice_bytes(manifest["caseKey"], "attn_max", 1)
        assert set(entry._attn_cache.keys()) == {"attn_head_2", "attn_max"}

    def test_inline_fallback_does_not_compute_attn_max_or_heads(self, monkeypatch):
        _disable_media_storage(monkeypatch)

        res = _make_sample_result(n_layers=3)
        manifest = pss.register_pacs_case("rid_fallback_lazy", res)
        assert manifest["transport"] == "inline_fallback"

        entry = pss._CASES[manifest["caseKey"]]
        assert "attn_max" not in entry._attn_cache
        assert not any(k.startswith("attn_head_") for k in entry._attn_cache)


class TestSliceBytesAndQuantization:
    def test_mri_uint16_quantization_and_axial_orientation(self, monkeypatch):
        _disable_media_storage(monkeypatch)

        vol = np.zeros((10, 8, 4), dtype=np.float32)
        vol[1, 2, 2] = 100.0
        vol[8, 6, 2] = 50.0
        res = _DummyResult(case_id="quant", volume=vol)
        manifest = pss.register_pacs_case("rid_quant", res)

        h, w = manifest["height"], manifest["width"]
        assert (h, w) == axial_view(vol, 0).shape == (8, 10)

        payload, mime = pss.get_pacs_slice_bytes(manifest["caseKey"], "mri", 2)
        assert mime == "application/octet-stream"
        assert len(payload) == h * w * 2

        arr = np.frombuffer(payload, dtype="<u2").reshape(h, w)
        expected_slice = axial_view(vol, 2)
        expected_u16 = np.rint(expected_slice / 100.0 * 65535.0).astype("<u2")
        np.testing.assert_array_equal(arr, expected_u16)

    def test_constant_volume_returns_all_zeros_and_safe_window(self, monkeypatch):
        _disable_media_storage(monkeypatch)

        vol = np.full((6, 6, 3), 42.0, dtype=np.float32)
        attn = np.full((2, 6, 6, 3), 7, dtype=np.int16)
        res = _DummyResult(case_id="const", volume=vol, attention=attn)
        manifest = pss.register_pacs_case("rid_const", res)

        for preset in ("default", "wide", "soft"):
            assert manifest["windowNormDefaults"][preset] == [0.0, 1.0]

        mri_bytes, _ = pss.get_pacs_slice_bytes(manifest["caseKey"], "mri", 1)
        assert np.all(np.frombuffer(mri_bytes, dtype="<u2") == 0)

        attn_bytes, _ = pss.get_pacs_slice_bytes(manifest["caseKey"], "attn_mean", 1)
        assert np.all(np.frombuffer(attn_bytes, dtype=np.uint8) == 0)

    def test_attention_and_seg_channels(self, monkeypatch):
        _disable_media_storage(monkeypatch)

        res = _make_sample_result(shape=(14, 10, 5), n_layers=3)
        manifest = pss.register_pacs_case("rid_channels", res)
        key = manifest["caseKey"]
        h, w = manifest["height"], manifest["width"]

        # attn_mean, attn_max, attn_head_h
        for ch, expected_vol in [
            ("attn_mean", res.attention.mean(axis=0, dtype=np.float32)),
            ("attn_max", res.attention.max(axis=0).astype(np.float32)),
            ("attn_head_1", res.attention[1].astype(np.float32)),
        ]:
            payload, mime = pss.get_pacs_slice_bytes(key, ch, 3)
            assert mime == "application/octet-stream"
            assert len(payload) == h * w
            got = np.frombuffer(payload, dtype=np.uint8).reshape(h, w)
            lo, hi = float(expected_vol.min()), float(expected_vol.max())
            ref = np.rint(
                np.clip((axial_view(expected_vol, 3) - lo) / (hi - lo), 0.0, 1.0) * 255.0
            ).astype(np.uint8)
            np.testing.assert_array_equal(got, ref)

        # seg binary 0/255
        seg_bytes, seg_mime = pss.get_pacs_slice_bytes(key, "seg", 4)
        assert seg_mime == "application/octet-stream"
        assert len(seg_bytes) == h * w
        seg_arr = np.frombuffer(seg_bytes, dtype=np.uint8).reshape(h, w)
        assert set(np.unique(seg_arr)).issubset({0, 255})
        expected_seg = (axial_view(res.segmentation, 4) > 0).astype(np.uint8) * 255
        np.testing.assert_array_equal(seg_arr, expected_seg)

    def test_error_conditions_raise_key_error(self):
        res = _make_sample_result(shape=(8, 8, 4), n_layers=2, with_attn=False, with_seg=False)
        manifest = pss.register_pacs_case("rid_errs", res)
        key = manifest["caseKey"]

        with pytest.raises(KeyError):
            pss.get_pacs_slice_bytes("nonexistent-key", "mri", 0)
        with pytest.raises(KeyError):
            pss.get_pacs_slice_bytes(key, "bogus_channel", 0)
        with pytest.raises(KeyError):
            pss.get_pacs_slice_bytes(key, "mri", -1)
        with pytest.raises(KeyError):
            pss.get_pacs_slice_bytes(key, "mri", 4)
        with pytest.raises(KeyError):
            pss.get_pacs_slice_bytes(key, "mri", True)  # type: ignore[arg-type]
        with pytest.raises(KeyError):
            pss.get_pacs_slice_bytes(key, "seg", 0)
        with pytest.raises(KeyError):
            pss.get_pacs_slice_bytes(key, "attn_mean", 0)

        res_with_attn = _make_sample_result(shape=(8, 8, 4), n_layers=2, with_attn=True)
        m2 = pss.register_pacs_case("rid_errs2", res_with_attn)
        with pytest.raises(KeyError):
            pss.get_pacs_slice_bytes(m2["caseKey"], "attn_head_2", 0)


class TestLRUEviction:
    def test_lru_evicts_oldest_and_respects_access_order(self):
        keys = []
        for idx in range(pss._MAX_CASES):
            m = pss.register_pacs_case(f"rid_{idx}", _make_sample_result(case_id=f"c{idx}"))
            keys.append(m["caseKey"])

        # Touch rid_0 so rid_1 becomes the least recently used
        pss.get_pacs_slice_bytes(keys[0], "mri", 0)

        # Adding one more case should evict rid_1 (not rid_0)
        m_extra = pss.register_pacs_case("rid_extra", _make_sample_result(case_id="extra"))
        assert m_extra["caseKey"] in pss._CASES
        assert keys[0] in pss._CASES
        assert keys[1] not in pss._CASES
        with pytest.raises(KeyError):
            pss.get_pacs_slice_bytes(keys[1], "mri", 0)

        # Adding one more evicts rid_2
        pss.register_pacs_case("rid_extra2", _make_sample_result(case_id="extra2"))
        assert keys[2] not in pss._CASES
        assert len(pss._CASES) == pss._MAX_CASES

    def test_evict_and_clear_store(self):
        m1 = pss.register_pacs_case("rid_a", _make_sample_result(case_id="a"))
        m2 = pss.register_pacs_case("rid_b", _make_sample_result(case_id="b"))

        pss.evict_pacs_case("rid_a")
        with pytest.raises(KeyError):
            pss.get_pacs_slice_bytes(m1["caseKey"], "mri", 0)
        # m2 still present
        pss.get_pacs_slice_bytes(m2["caseKey"], "mri", 0)

        pss.clear_pacs_store()
        assert len(pss._CASES) == 0
        with pytest.raises(KeyError):
            pss.get_pacs_slice_bytes(m2["caseKey"], "mri", 0)


class TestMediaFileHandlerHook:
    def test_returns_false_when_storage_uninitialized(self, monkeypatch):
        _disable_media_storage(monkeypatch)
        assert pss.install_pacs_media_hook() is False

    def test_intercepts_pacs_and_passes_through_normal_media(self, monkeypatch):
        pytest.importorskip("streamlit")
        from streamlit.runtime.media_file_storage import (
            MediaFileKind,
            MediaFileStorageError,
        )
        from streamlit.runtime.memory_media_file_storage import (
            MemoryFile,
            MemoryMediaFileStorage,
        )

        storage = MemoryMediaFileStorage("/media")
        file_id = storage.load_and_get_id(b"png-bytes", "image/png", MediaFileKind.MEDIA)
        _attach_media_storage(monkeypatch, storage)

        assert pss.install_pacs_media_hook() is True
        # Idempotent second call does not re-wrap
        wrapped_fn = storage.get_file
        assert pss.install_pacs_media_hook() is True
        assert storage.get_file is wrapped_fn

        res = _make_sample_result(shape=(12, 10, 4), n_layers=2)
        manifest = pss.register_pacs_case("rid_hook", res)
        assert manifest["transport"] == "lazy_http"
        assert manifest["inlineFallback"] is None

        # Standard Streamlit media file passes through untouched
        normal_mf = storage.get_file(f"{file_id}.png")
        assert isinstance(normal_mf, MemoryFile)
        assert normal_mf.content == b"png-bytes"
        assert normal_mf.mimetype == "image/png"

        # PACS media file is intercepted and served lazily
        pacs_name = f"npc_pacs__{manifest['caseKey']}__mri__2.bin"
        pacs_mf = storage.get_file(pacs_name)
        assert isinstance(pacs_mf, MemoryFile)
        assert pacs_mf.mimetype == "application/octet-stream"
        assert pacs_mf.kind == MediaFileKind.MEDIA
        assert pacs_mf.filename == pacs_name
        expected_bytes, _ = pss.get_pacs_slice_bytes(manifest["caseKey"], "mri", 2)
        assert pacs_mf.content == expected_bytes

        # Missing PACS slice or missing ordinary file raises MediaFileStorageError
        with pytest.raises(MediaFileStorageError):
            storage.get_file(f"npc_pacs__{manifest['caseKey']}__mri__99.bin")
        with pytest.raises(MediaFileStorageError):
            storage.get_file("npc_pacs__unknown-key__mri__0.bin")
        with pytest.raises(MediaFileStorageError):
            storage.get_file("does_not_exist.png")


class TestInlineFallbackAndManifest:
    def test_inline_fallback_decodes_to_exact_shapes_and_json_serializable(self, monkeypatch):
        _disable_media_storage(monkeypatch)

        res = _make_sample_result(shape=(14, 10, 5), n_layers=3)
        manifest = pss.register_pacs_case("rid__weird!!prefix", res)

        # JSON-serializable without numpy scalars
        dumped = json.dumps(manifest)
        assert isinstance(dumped, str)

        assert "__" not in manifest["caseKey"]
        assert manifest["urlPrefix"] == "npc_pacs"
        assert manifest["transport"] == "inline_fallback"
        assert manifest["nSlices"] == 5
        assert manifest["nLayers"] == 3
        assert manifest["hasSeg"] is True
        assert manifest["hasAttention"] is True
        assert manifest["segSlices"] == [2, 4]
        assert manifest["peakTumourSlice"] == 4
        assert manifest["defaultSlice"] == 4
        assert manifest["windowPresets"] == {
            "default": [25, 99],
            "wide": [1, 99],
            "soft": [10, 95],
        }
        for preset in ("default", "wide", "soft"):
            lo, hi = manifest["windowNormDefaults"][preset]
            assert 0.0 <= lo < hi <= 1.0

        fb = manifest["inlineFallback"]
        assert fb is not None
        h, w = manifest["height"], manifest["width"]
        for key in ("mri_u8", "attn_mean_u8", "seg_u8"):
            assert isinstance(fb[key], list)
            assert len(fb[key]) == 5
            arr = np.frombuffer(base64.b64decode(fb[key][4]), dtype=np.uint8).reshape(h, w)
            assert arr.shape == (h, w)

        seg4 = np.frombuffer(base64.b64decode(fb["seg_u8"][4]), dtype=np.uint8).reshape(h, w)
        np.testing.assert_array_equal(
            seg4, (axial_view(res.segmentation, 4) > 0).astype(np.uint8) * 255
        )

    def test_no_attention_no_seg_manifest_fields(self, monkeypatch):
        _disable_media_storage(monkeypatch)

        res = _make_sample_result(shape=(10, 8, 7), with_attn=False, with_seg=False)
        manifest = pss.register_pacs_case("rid_plain", res)
        assert manifest["hasSeg"] is False
        assert manifest["hasAttention"] is False
        assert manifest["nLayers"] == 0
        assert manifest["segSlices"] == []
        assert manifest["peakTumourSlice"] is None
        assert manifest["defaultSlice"] == 3
        assert manifest["peakAttnSlice"] == 3
        assert manifest["inlineFallback"]["attn_mean_u8"] is None
        assert manifest["inlineFallback"]["seg_u8"] is None

    def test_case_key_collision_free(self):
        # Distinct rids that sanitize to the exact same slug must yield distinct caseKeys
        r1 = _make_sample_result(case_id="c1")
        r2 = _make_sample_result(case_id="c2")
        m1 = pss.register_pacs_case("case!!1", r1)
        m2 = pss.register_pacs_case("case??1", r2)
        assert m1["caseKey"] != m2["caseKey"]
        assert "__" not in m1["caseKey"]
        assert "__" not in m2["caseKey"]


class TestNonSquareOrientation:
    def test_nonsquare_128_96_8_orientation_and_dimensions(self, monkeypatch):
        _disable_media_storage(monkeypatch)

        vol = np.zeros((128, 96, 8), dtype=np.float32)
        attn = np.zeros((2, 128, 96, 8), dtype=np.int16)
        seg = np.zeros((128, 96, 8), dtype=np.uint8)

        # Place an asymmetric marker at (x=15, y=70, z=3)
        vol[15, 70, 3] = 500.0
        attn[:, 15, 70, 3] = 1000
        seg[15, 70, 3] = 1

        res = _DummyResult(case_id="nonsq", volume=vol, attention=attn, segmentation=seg)
        manifest = pss.register_pacs_case("rid_nonsq", res)

        ref_shape = axial_view(vol, 0).shape
        assert ref_shape == (96, 128)
        assert manifest["height"] == 96
        assert manifest["width"] == 128

        mri_bytes, _ = pss.get_pacs_slice_bytes(manifest["caseKey"], "mri", 3)
        mri_arr = np.frombuffer(mri_bytes, dtype="<u2").reshape(96, 128)
        expected_mri_coord = np.unravel_index(np.argmax(axial_view(vol, 3)), (96, 128))
        assert np.unravel_index(np.argmax(mri_arr), (96, 128)) == expected_mri_coord
        assert mri_arr[expected_mri_coord] == 65535

        attn_bytes, _ = pss.get_pacs_slice_bytes(manifest["caseKey"], "attn_mean", 3)
        attn_arr = np.frombuffer(attn_bytes, dtype=np.uint8).reshape(96, 128)
        assert np.unravel_index(np.argmax(attn_arr), (96, 128)) == expected_mri_coord
        assert attn_arr[expected_mri_coord] == 255

        seg_bytes, _ = pss.get_pacs_slice_bytes(manifest["caseKey"], "seg", 3)
        seg_arr = np.frombuffer(seg_bytes, dtype=np.uint8).reshape(96, 128)
        assert np.unravel_index(np.argmax(seg_arr), (96, 128)) == expected_mri_coord
        assert seg_arr[expected_mri_coord] == 255


class TestAttentionResolutionGrid:
    def test_standard_8x8_without_and_with_lr_merge(self):
        g_base = pss.compute_attention_grid(320, 320, dual_crop=False, lr_merge=False)
        assert g_base["cols"] == 8
        assert g_base["rows"] == 8
        assert g_base["cellWidthPx"] == 40.0
        assert g_base["cellHeightPx"] == 40.0
        assert g_base["xEdges"] == [float(i * 40) for i in range(9)]
        assert g_base["yEdges"] == [float(i * 40) for i in range(9)]
        assert g_base["directCells"] == 64
        assert g_base["totalCells"] == 64
        assert g_base["interpolatedCells"] == []
        assert "8×8" in g_base["summary"]
        assert "40×40 px/cell" in g_base["summary"]

        g_lr = pss.compute_attention_grid(320, 320, dual_crop=False, lr_merge=True)
        assert g_lr["cols"] == 8
        assert g_lr["rows"] == 8
        assert g_lr["xEdges"] == g_base["xEdges"]
        assert g_lr["yEdges"] == g_base["yEdges"]
        assert g_lr["directCells"] == 64
        assert g_lr["interpolatedCells"] == []
        assert "L↔R" in g_lr["modeLabel"]

    def test_d1_shifted_exact_rf_grid_without_and_with_lr_merge(self):
        g_d1 = pss.compute_attention_grid(320, 320, dual_crop=True, lr_merge=False)
        assert g_d1["cols"] == 10
        assert g_d1["rows"] == 10
        assert g_d1["cellWidthPx"] == 32.0
        assert g_d1["cellHeightPx"] == 32.0
        assert g_d1["xEdges"] == [float(i * 32) for i in range(11)]
        assert g_d1["yEdges"] == [float(i * 32) for i in range(11)]
        assert g_d1["totalCells"] == 100
        assert g_d1["directCells"] == 92
        assert len(g_d1["interpolatedCells"]) == 8
        assert "10×10" in g_d1["summary"]
        assert "32×32 px/cell" in g_d1["summary"]
        assert "92/100 RF" in g_d1["summary"]

        g_d1_lr = pss.compute_attention_grid(320, 320, dual_crop=True, lr_merge=True)
        assert g_d1_lr["cols"] == 10
        assert g_d1_lr["rows"] == 10
        assert g_d1_lr["xEdges"] == [float(i * 32) for i in range(11)]
        assert g_d1_lr["yEdges"] == [float(i * 32) for i in range(11)]
        assert g_d1_lr["totalCells"] == 100
        assert g_d1_lr["directCells"] == 100
        assert g_d1_lr["interpolatedCells"] == []
        assert "100/100 RF" in g_d1_lr["summary"]

    def test_register_pacs_case_emits_attention_grid_matching_options(self):
        vol = np.zeros((320, 320, 4), dtype=np.float32)
        attn = np.zeros((4, 320, 320, 4), dtype=np.int16)

        res_orig = _DummyResult(case_id="c_orig", volume=vol, attention=attn)
        res_orig.dual_crop = False
        res_orig.lr_merge = False
        m_orig = pss.register_pacs_case("rid_grid_orig", res_orig)
        assert m_orig["attentionGrid"]["cols"] == 8
        assert m_orig["attentionGrid"]["rows"] == 8

        res_d1_lr = _DummyResult(case_id="c_d1_lr", volume=vol, attention=attn)
        res_d1_lr.dual_crop = True
        res_d1_lr.lr_merge = True
        m_d1_lr = pss.register_pacs_case("rid_grid_d1_lr", res_d1_lr)
        assert m_d1_lr["attentionGrid"]["cols"] == 10
        assert m_d1_lr["attentionGrid"]["rows"] == 10
        assert m_d1_lr["attentionGrid"]["directCells"] == 100
        assert m_d1_lr["attentionGrid"]["dualCrop"] is True
        assert m_d1_lr["attentionGrid"]["lrMerge"] is True

    def test_small_and_nonsquare_volumes_produce_valid_monotonic_edges(self):
        for dual in (False, True):
            for lr in (False, True):
                g = pss.compute_attention_grid(128, 96, dual_crop=dual, lr_merge=lr)
                assert g["xEdges"][0] == 0.0
                assert g["xEdges"][-1] == 128.0
                assert g["yEdges"][0] == 0.0
                assert g["yEdges"][-1] == 96.0
                assert all(a < b for a, b in zip(g["xEdges"], g["xEdges"][1:]))
                assert all(a < b for a, b in zip(g["yEdges"], g["yEdges"][1:]))
                assert len(g["xEdges"]) == g["cols"] + 1
                assert len(g["yEdges"]) == g["rows"] + 1

