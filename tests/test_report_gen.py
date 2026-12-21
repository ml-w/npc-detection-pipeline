import re
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from inference_api import InferenceResult
import utils.report_gen as report_gen
from utils.report_gen import (
    RUO_DISCLAIMER,
    align_segmentation_to_image,
    array_to_png_buffer,
    classify_case,
    compute_lesion_volume_cm3,
    draw_attention_selected_grid,
    draw_image_grid,
    extract_display_image,
    fit_image_size,
    generate_kv,
    generate_report,
    get_overall_diagnosis,
    images_geometrically_aligned,
    make_attention_grid,
    make_grid_np,
    make_placeholder_image,
    resolve_branding,
    resolve_fonts,
    resolve_logo_bytes,
    safe_text,
    select_top_attention_slices,
    _largest_connected_component_3d,
)


def _make_result(
    *,
    score: float = 0.85,
    decision: bool = True,
    with_img: bool = True,
    with_seg: bool = True,
    empty_seg: bool = False,
    mismatched_seg: bool = False,
    with_attention: bool = False,
    raw_outputs=None,
    warnings=None,
    dicom_tags=None,
) -> InferenceResult:
    img = None
    if with_img:
        img = sitk.Image(128, 128, 25, sitk.sitkFloat32)
        img.SetSpacing((0.5, 0.5, 4.0))
        img = sitk.AdditiveGaussianNoise(img, 10.0)

    seg = None
    if with_seg:
        if mismatched_seg:
            seg = sitk.Image(64, 64, 15, sitk.sitkUInt8)
            seg.SetSpacing((1.0, 1.0, 6.0))
            seg.SetOrigin((5.0, 5.0, 4.0))
            if not empty_seg:
                seg[25:35, 25:35, 5:10] = 1
        else:
            seg = sitk.Image(128, 128, 25, sitk.sitkUInt8)
            seg.SetSpacing((0.5, 0.5, 4.0))
            if not empty_seg:
                seg[60:70, 60:70, 10:15] = 1

    volume = None
    attention = None
    if with_attention:
        volume = np.random.default_rng(42).normal(100.0, 20.0, (64, 64, 12)).astype(np.float32)
        attention = np.random.default_rng(7).integers(0, 1000, (2, 64, 64, 12), dtype=np.int16)

    default_tags = {
        "PatientName": "Doe^John <&>",
        "PatientID": "123456",
        "PatientSex": "M",
        "PatientAge": "045Y",
        "StudyDate": "20231027",
        "StationName": "MAGNETOM_SKYRA",
        "protocol": "T2W_FS_AXIAL",
        "SeriesDescription": "Ax T2 FS TSE",
        "Modality": "MR",
        "SeriesNumber": "7",
    }
    if dicom_tags is not None:
        default_tags = dicom_tags

    return InferenceResult(
        case_id="TEST001",
        score=score,
        decision=decision,
        device="cpu",
        input_kind="nifti",
        normalized=True,
        raw_outputs=raw_outputs or [0.85, 0.5, 0.4],
        elapsed_s=1.2,
        input_hash="abcdef1234567890",
        dual_crop=False,
        warnings=list(warnings or []),
        volume=volume,
        attention=attention,
        normalized_image=img,
        segmentation_image=seg,
        dicom_tags=default_tags,
    )


def _extract_pdf_text_and_pages(pdf_bytes: bytes):
    """Decompress FlateDecode / ASCII85+FlateDecode streams to inspect text and page count."""
    import base64

    chunks = [pdf_bytes.decode("latin-1", errors="ignore")]
    for match in re.finditer(rb"stream\r?\n(.*?)endstream", pdf_bytes, re.DOTALL):
        raw = match.group(1)
        decoded = None
        try:
            decoded = zlib.decompress(raw)
        except zlib.error:
            stripped = raw.strip()
            if stripped.endswith(b"~>"):
                stripped = stripped[:-2]
            if stripped.startswith(b"<~"):
                stripped = stripped[2:]
            try:
                decoded = zlib.decompress(base64.a85decode(stripped, adobe=False))
            except Exception:
                pass
        if decoded is not None:
            chunks.append(decoded.decode("latin-1", errors="ignore"))
    combined = "\n".join(chunks)
    page_count = len(re.findall(rb"/Type\s*/Page\b(?!s)", pdf_bytes))
    return page_count, combined


# ---------------------------------------------------------------------------
# Pure unit tests (run without reportlab, torch, cv2, matplotlib, imageio)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_report_gen_imports_without_heavy_dependencies():
    code = (
        "import sys, utils.report_gen; "
        "bad = {'torch', 'torchvision', 'matplotlib', 'imageio', 'cv2'} & set(sys.modules); "
        "assert not bad, f'Unexpected heavy imports: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.unit
def test_classification_aligns_with_decision_even_without_localization():
    # High score with localize=False must stay Suspicious, never Ambiguous or "0 in N slices".
    cls = classify_case(score=0.95, decision=True, lesion_vol=0.0, localized=False, unicode_capable=True)
    assert cls["code"] == 1
    assert cls["is_suspicious"] is True
    assert cls["headline"] == "Suspicious for NPC"
    assert "Ambiguous" not in cls["recommendation"]
    assert "Not computed" in cls["lesion_vol_text"]
    assert "0 in" not in cls["slice_caption"]
    assert get_overall_diagnosis(0.0, 0.95, decision=True, localized=False) == 1

    # Boundary score == 0.50 -> Suspicious
    cls_edge = classify_case(score=0.50, decision=None, lesion_vol=0.0, localized=True)
    assert cls_edge["is_suspicious"] is True
    assert cls_edge["code"] == 1

    # Low score with non-zero lesion volume -> Not suspicious, distinct lesion volume retained
    cls_neg = classify_case(score=0.20, decision=False, lesion_vol=5.25, localized=True, unicode_capable=True)
    assert cls_neg["is_suspicious"] is False
    assert cls_neg["code"] == 0
    assert cls_neg["headline"] == "Not suspicious for NPC"
    assert cls_neg["lesion_vol_text"] == "5.25 cm\u00b3"


@pytest.mark.unit
def test_spatial_grid_mismatch_resampling_and_physical_volume():
    img = sitk.Image(128, 128, 25, sitk.sitkFloat32)
    img.SetSpacing((0.5, 0.5, 4.0))
    arr_img = np.linspace(0, 1000, 25 * 128 * 128, dtype=np.float32).reshape(25, 128, 128)
    img_arr = sitk.GetImageFromArray(arr_img)
    img_arr.CopyInformation(img)

    # Different grid size, spacing, and origin
    seg = sitk.Image(64, 64, 15, sitk.sitkUInt8)
    seg.SetSpacing((1.0, 1.0, 6.0))
    seg.SetOrigin((4.0, 4.0, 8.0))
    seg[25:35, 25:35, 5:10] = 1  # 10 * 10 * 5 = 500 voxels * (1 * 1 * 6 mm^3) = 3000 mm^3 = 3.0 cm^3

    assert not images_geometrically_aligned(img_arr, seg)
    vol_cm3 = compute_lesion_volume_cm3(seg)
    assert pytest.approx(vol_cm3, rel=1e-4) == 3.0

    aligned = align_segmentation_to_image(img_arr, seg)
    assert images_geometrically_aligned(img_arr, aligned)
    assert aligned.GetSize() == img_arr.GetSize()

    grid, sn = draw_image_grid(img_arr, seg, mode=1, return_num_seg=True)
    assert grid.dtype == np.uint8
    assert grid.ndim == 3 and grid.shape[2] == 3
    assert sn[0] > 0 and sn[1] == 25


@pytest.mark.unit
def test_generate_kv_html_escaping_and_color_sanitization():
    out = generate_kv(
        "Key <&>",
        '<script>alert("x")</script>',
        unit=" cm³",
        color="not-a-color",
        bold=True,
        underline=True,
        unicode_capable=False,
    )
    assert "&lt;script&gt;" in out
    assert "&amp;" in out
    assert "cm3" in out
    assert 'color="#000000"' in out
    assert "<script>" not in out


@pytest.mark.unit
def test_empty_segmentation_handling():
    img = sitk.Image(64, 64, 10, sitk.sitkFloat32)
    img = sitk.AdditiveGaussianNoise(img, 5.0)
    empty_seg = sitk.Image(64, 64, 10, sitk.sitkUInt8)

    assert compute_lesion_volume_cm3(None) == 0.0
    assert compute_lesion_volume_cm3(empty_seg) == 0.0

    grid1, sn1 = draw_image_grid(img, empty_seg, mode=1, return_num_seg=True)
    assert grid1.dtype == np.uint8 and sn1 == (0, 10)

    grid2, sn2 = draw_image_grid(img, empty_seg, mode=2, return_num_seg=True)
    assert grid2.dtype == np.uint8 and sn2 == (0, 10)


@pytest.mark.unit
def test_normalized_image_none_fallbacks():
    # Fallback 1: volume present when normalized_image is None
    vol = np.random.default_rng(1).uniform(0, 255, (64, 64, 10)).astype(np.float32)
    res_vol = InferenceResult(
        case_id="V1",
        score=0.7,
        decision=True,
        device="cpu",
        input_kind="nifti",
        normalized=False,
        raw_outputs=[0.8, 0.5, 0.4],
        elapsed_s=0.5,
        input_hash="h1",
        dual_crop=False,
        volume=vol,
        normalized_image=None,
    )
    extracted = extract_display_image(res_vol)
    assert extracted is not None
    assert extracted.GetSize() == (64, 64, 10)

    # Fallback 2: both normalized_image and volume are None -> placeholder image
    res_empty = InferenceResult(
        case_id="V2",
        score=0.1,
        decision=False,
        device="cpu",
        input_kind="nifti",
        normalized=False,
        raw_outputs=[-2.0, 0.5, -1.5],
        elapsed_s=0.5,
        input_hash="h2",
        dual_crop=False,
        volume=None,
        normalized_image=None,
    )
    assert extract_display_image(res_empty) is None
    grid, sn = draw_image_grid(None, None, return_num_seg=True)
    assert grid.dtype == np.uint8 and grid.shape[2] == 3 and sn == (0, 0)


@pytest.mark.unit
def test_int16_float32_windowing_and_last_slice_boundary():
    arr = np.linspace(-500, 1500, 6 * 64 * 64, dtype=np.int16).reshape(6, 64, 64)
    img = sitk.GetImageFromArray(arr)
    seg = sitk.Image(64, 64, 6, sitk.sitkUInt8)
    # Lesion exclusively on the final slice (z=5) exercises disp_u off-by-one fix
    seg[24:40, 24:40, 5:6] = 1

    grid_m0 = make_grid_np(arr[:3], nrow=3, normalize=True)
    assert grid_m0.dtype == np.uint8 and grid_m0.max() > 0

    grid_m2, sn = draw_image_grid(img, seg, mode=2, return_num_seg=True)
    assert grid_m2.dtype == np.uint8
    assert grid_m2.shape[0] > 0 and grid_m2.shape[1] > 0
    assert sn == (1, 6)


@pytest.mark.unit
def test_make_attention_grid_and_png_buffer():
    vol = np.random.default_rng(11).normal(50, 10, (32, 32, 5)).astype(np.float32)
    attn = np.random.default_rng(12).uniform(0, 1, (2, 32, 32, 5)).astype(np.float32)
    grid = make_attention_grid(vol, attn, ncol=3)
    assert grid.dtype == np.uint8
    assert grid.ndim == 3 and grid.shape[2] == 3

    buf = array_to_png_buffer(grid)
    assert buf.getvalue()[:8] == b"\x89PNG\r\n\x1a\n"

    empty_grid = make_attention_grid(np.zeros((32, 32, 0), dtype=np.float32), attn)
    assert empty_grid.dtype == np.uint8


@pytest.mark.unit
def test_font_resolution_safe_text_and_fit_image_size():
    fonts = resolve_fonts()
    assert {"serif", "serif_bold", "serif_italic", "sans", "sans_bold", "mono", "unicode_capable"} <= set(fonts)

    assert safe_text("NPC → Endo, 1.5 cm³", unicode_capable=False) == "NPC -> Endo, 1.5 cm3"
    assert safe_text("NPC → Endo, 1.5 cm³", unicode_capable=True) == "NPC → Endo, 1.5 cm³"

    w, h = fit_image_size(1000, 500, 200.0, 200.0)
    assert w == pytest.approx(200.0) and h == pytest.approx(100.0)
    w2, h2 = fit_image_size(500, 1000, 200.0, 200.0)
    assert w2 == pytest.approx(100.0) and h2 == pytest.approx(200.0)


@pytest.mark.unit
def test_branding_and_logo_resolution(monkeypatch):
    monkeypatch.delenv("NPC_REPORT_LOGO", raising=False)
    monkeypatch.delenv("NPC_REPORT_INSTITUTION", raising=False)
    monkeypatch.delenv("NPC_REPORT_DEPARTMENT", raising=False)

    logo = resolve_logo_bytes()
    assert logo is not None and len(logo) > 0

    monkeypatch.setenv("NPC_REPORT_LOGO", "")
    assert resolve_logo_bytes() is None

    monkeypatch.setenv("NPC_REPORT_INSTITUTION", "Custom Hospital")
    monkeypatch.setenv("NPC_REPORT_DEPARTMENT", "Radiology Unit")
    branding = resolve_branding()
    assert branding["institution"] == "Custom Hospital"
    assert branding["department"] == "Radiology Unit"
    assert branding["logo_bytes"] is None


@pytest.mark.unit
def test_generate_report_requires_reportlab_cleanly(tmp_path):
    if report_gen._HAS_REPORTLAB:
        pytest.skip("reportlab is installed in this environment")
    with pytest.raises(ImportError, match="reportlab"):
        generate_report(_make_result(), tmp_path / "out.pdf")


# ---------------------------------------------------------------------------
# Full ReportLab PDF tests (run whenever reportlab is installed)
# ---------------------------------------------------------------------------


@pytest.mark.report
def test_generate_report_with_segmentation_pdf_structure(tmp_path):
    pytest.importorskip("reportlab")
    output_pdf = tmp_path / "test_report.pdf"
    res = _make_result(with_seg=True, warnings=["Low slice count detected"])
    returned = generate_report(res, output_pdf)
    assert returned == output_pdf
    raw = output_pdf.read_bytes()
    assert raw.startswith(b"%PDF-")

    pages, text = _extract_pdf_text_and_pages(raw)
    assert pages == 2
    assert "RESEARCH USE ONLY" in text
    assert "Suspicious for NPC" in text
    assert "Pipeline Warnings" in text
    assert "** NPC **" not in text
    assert ">Grade:" not in text
    assert "metastic" not in text
    for field in ("impression_grade_1", "impression_grade_2", "impression_grade_3", "impression_grade_4", "clinical_comment"):
        assert field in text


@pytest.mark.report
def test_generate_report_without_segmentation_1page_high_score(tmp_path):
    pytest.importorskip("reportlab")
    output_pdf = tmp_path / "test_report_noseg.pdf"
    res = _make_result(score=0.95, decision=True, with_seg=False)
    generate_report(res, output_pdf)
    raw = output_pdf.read_bytes()
    assert raw.startswith(b"%PDF-")

    pages, text = _extract_pdf_text_and_pages(raw)
    assert pages == 1
    assert "RESEARCH USE ONLY" in text
    assert "Suspicious for NPC" in text
    assert "Ambiguous; recommend" not in text
    assert "0 in" not in text


@pytest.mark.report
def test_generate_report_with_attention_and_mismatched_grid_and_custom_branding(tmp_path, monkeypatch):
    pytest.importorskip("reportlab")
    monkeypatch.setenv("NPC_REPORT_LOGO", "")
    output_pdf = tmp_path / "test_report_attn.pdf"
    res = _make_result(
        score=0.25,
        decision=False,
        with_img=False,
        with_seg=True,
        mismatched_seg=True,
        with_attention=True,
        dicom_tags={
            "PatientName": "Very Long Patient Name <&> With Special Chars " * 2,
            "PatientID": "PID-999999",
            "SeriesDescription": "Ax T2W FS TSE Long Series Description",
            "Modality": "MR",
            "SeriesNumber": "12",
        },
    )
    generate_report(res, output_pdf, institution="Test Medical Center", department="AI Radiology")
    raw = output_pdf.read_bytes()
    assert raw.startswith(b"%PDF-")

    pages, text = _extract_pdf_text_and_pages(raw)
    assert pages == 2
    assert "Test Medical Center" in text
    assert "Not suspicious for NPC" in text
    assert "RESEARCH USE ONLY" in text


@pytest.mark.unit
def test_select_top_attention_slices_with_segmentation_prefers_attention_over_area():
    # Single 6-connected primary tumour spanning slices 2..6.
    # Slice 4 has a MUCH larger area (20x20=400 px) but low attention (10).
    # Slices 2, 5, 6 have smaller areas (4x4=16 px) but higher attention (80, 90, 70).
    seg = np.zeros((32, 32, 10), dtype=np.uint8)
    seg[10:14, 10:14, 2] = 1
    seg[10:14, 10:14, 3] = 1
    seg[4:24, 4:24, 4] = 1  # largest area, low attention
    seg[10:14, 10:14, 5] = 1
    seg[10:14, 10:14, 6] = 1

    # 4D attention (2 layers, H, W, S)
    attn = np.zeros((2, 32, 32, 10), dtype=np.float32)
    # Huge distractor outside tumour on slice 0 must be ignored
    attn[:, 0:4, 0:4, 0] = 999.0
    attn[:, 10:14, 10:14, 2] = 80.0
    attn[:, 10:14, 10:14, 3] = 50.0
    attn[:, 4:24, 4:24, 4] = 10.0
    attn[:, 10:14, 10:14, 5] = 90.0
    attn[:, 10:14, 10:14, 6] = 70.0

    idx, meta = select_top_attention_slices(attn, segmentation=seg, n=3, reduce="mean")
    assert idx == [2, 5, 6]  # ascending spatial order, beats slice 4's larger area
    assert meta["mode"] == "primary_tumour_attention"
    assert meta["n_seg_slices"] == 5
    assert meta["n_primary_slices"] == 5
    assert meta["n_total_slices"] == 10
    assert meta["primary_mask"] is not None and meta["primary_mask"].dtype == bool

    # Verify reduce="max" and 3D attention input
    attn_max_diff = attn.copy()
    attn_max_diff[0, 10:14, 10:14, 3] = 120.0
    attn_max_diff[1, 10:14, 10:14, 3] = 0.0  # mean=60 (loses to 70), max=120 (wins)
    idx_max, _ = select_top_attention_slices(attn_max_diff, segmentation=seg, n=3, reduce="max")
    assert idx_max == [2, 3, 5]

    attn_3d = attn.mean(axis=0)
    idx_3d, meta_3d = select_top_attention_slices(attn_3d, segmentation=seg, n=3)
    assert idx_3d == [2, 5, 6]
    assert meta_3d["mode"] == "primary_tumour_attention"

    # Tie-break on mean using max attention inside primary tumour mask
    attn_tie = np.zeros((32, 32, 10), dtype=np.float32)
    attn_tie[10:14, 10:14, 2] = 50.0  # mean=50, max=50
    attn_tie[10:14, 10:14, 3] = 50.0  # mean=50, max=50
    attn_tie[10:14, 10:14, 4] = 50.0  # mean=50, max=50
    attn_tie[10:14, 10:14, 5] = 47.0
    attn_tie[10, 10, 5] = 95.0  # 1*95 + 15*47 = 800 -> exact mean=50.0, max=95.0 (wins tie-break)
    attn_tie[10:14, 10:14, 6] = 10.0
    idx_tie, _ = select_top_attention_slices(attn_tie, segmentation=seg, n=3)
    assert idx_tie == [2, 3, 5]


@pytest.mark.unit
def test_select_top_attention_slices_primary_tumour_isolation_and_numpy_fallback():
    seg = np.zeros((32, 32, 12), dtype=np.uint8)
    # Primary tumour: 6x6x4 = 144 voxels across slices 3..6
    seg[12:18, 12:18, 3:7] = 1
    # Disconnected tiny secondary island on slice 10: 2x2x1 = 4 voxels
    seg[2:4, 2:4, 10] = 1

    lcc_sitk = _largest_connected_component_3d(seg > 0, use_sitk=True)
    lcc_numpy = _largest_connected_component_3d(seg > 0, use_sitk=False)
    assert np.array_equal(lcc_sitk, lcc_numpy)
    assert int(lcc_sitk.sum()) == 144
    assert not lcc_sitk[:, :, 10].any()

    attn = np.zeros((2, 32, 32, 12), dtype=np.float32)
    attn[:, 2:4, 2:4, 10] = 1000.0  # huge attention on secondary island MUST be ignored
    attn[:, 12:18, 12:18, 3] = 20.0
    attn[:, 12:18, 12:18, 4] = 85.0
    attn[:, 12:18, 12:18, 5] = 40.0
    attn[:, 12:18, 12:18, 6] = 95.0

    idx, meta = select_top_attention_slices(attn, segmentation=seg, n=3)
    assert idx == [4, 5, 6]
    assert 10 not in idx
    assert meta["mode"] == "primary_tumour_attention"
    assert meta["n_seg_slices"] == 5
    assert meta["n_primary_slices"] == 4
    assert meta["n_total_slices"] == 12
    assert np.array_equal(meta["primary_mask"], lcc_sitk)


@pytest.mark.unit
def test_select_top_attention_slices_without_segmentation():
    attn = np.zeros((2, 16, 16, 10), dtype=np.float32)
    # Peak focal attention on slices 9, 1, 7 (given out of spatial order)
    attn[:, 5, 5, 9] = 900.0
    attn[:, 3, 8, 1] = 800.0
    attn[:, 10, 2, 7] = 700.0
    attn[:, :, :, 4] = 50.0  # high mean across slice, lower peak than focal slices

    idx_none, meta_none = select_top_attention_slices(attn, segmentation=None, n=3)
    assert idx_none == [1, 7, 9]  # ascending spatial order
    assert meta_none["mode"] == "global_attention"
    assert meta_none["n_seg_slices"] == 0
    assert meta_none["n_total_slices"] == 10
    assert meta_none["primary_mask"] is None

    empty_seg = np.zeros((16, 16, 10), dtype=np.uint8)
    idx_empty, meta_empty = select_top_attention_slices(attn, segmentation=empty_seg, n=3)
    assert idx_empty == [1, 7, 9]
    assert meta_empty["mode"] == "global_attention"
    assert meta_empty["n_seg_slices"] == 0
    assert meta_empty["primary_mask"] is None


@pytest.mark.unit
def test_draw_attention_selected_grid_variants():
    rng = np.random.default_rng(123)
    vol = rng.normal(100.0, 20.0, (64, 64, 10)).astype(np.float32)
    attn = np.zeros((2, 64, 64, 10), dtype=np.float32)
    seg = np.zeros((64, 64, 10), dtype=np.uint8)
    seg[24:40, 24:40, 2:6] = 1
    attn[:, 24:40, 24:40, 2] = 90.0
    attn[:, 24:40, 24:40, 3] = 20.0
    attn[:, 24:40, 24:40, 4] = 80.0
    attn[:, 24:40, 24:40, 5] = 70.0

    img_cfg = {"max_slice_size": 48, "padding_size": 16, "nrow": 3, "n": 3}
    # 1) With segmentation (>=3 slices): cropped, contoured, RGB uint8
    grid_seg, idx_seg, meta_seg = draw_attention_selected_grid(
        vol, attn, segmentation=seg, n=3, image_setting=img_cfg, margins=2
    )
    assert idx_seg == [2, 4, 5]
    assert meta_seg["mode"] == "primary_tumour_attention"
    assert grid_seg.dtype == np.uint8 and grid_seg.ndim == 3 and grid_seg.shape[2] == 3
    # Contour pixels are tinted toward orange (R > G and R > B)
    assert np.any((grid_seg[..., 0].astype(int) - grid_seg[..., 2].astype(int)) > 40)

    # 2) Fewer than 3 tumour slices: pads cleanly to 3-tile row width
    seg_short = np.zeros((64, 64, 10), dtype=np.uint8)
    seg_short[24:40, 24:40, 4:6] = 1  # only 2 slices
    grid_short, idx_short, meta_short = draw_attention_selected_grid(
        vol, attn, segmentation=seg_short, n=3, image_setting=img_cfg, margins=2
    )
    assert idx_short == [4, 5]
    assert meta_short["n_primary_slices"] == 2
    assert grid_short.dtype == np.uint8
    assert grid_short.shape == grid_seg.shape  # padded to identical 3-tile layout

    # 3) Without segmentation: full axial view tiles for top 3 peak-attention slices
    attn_global = np.zeros((2, 64, 64, 10), dtype=np.float32)
    attn_global[:, 10, 10, 8] = 100.0
    attn_global[:, 20, 20, 1] = 95.0
    attn_global[:, 30, 30, 5] = 90.0
    grid_noseg, idx_noseg, meta_noseg = draw_attention_selected_grid(
        vol, attn_global, segmentation=None, n=3, image_setting=img_cfg, margins=2
    )
    assert idx_noseg == [1, 5, 8]
    assert meta_noseg["mode"] == "global_attention"
    assert grid_noseg.dtype == np.uint8 and grid_noseg.shape == (64 + 4, 3 * 64 + 4 * 2, 3)


@pytest.mark.report
def test_report_frames_restored_and_attention_page1_end_to_end(tmp_path):
    pytest.importorskip("reportlab")

    # 1) Verify restored structural frame boundaries and non-overlapping layout
    probe_pdf = tmp_path / "frames_probe.pdf"
    canvas = report_gen.ReportGen_NPC_Screening(str(probe_pdf))
    canvas.build_frames()
    assert canvas.logo_frame.showBoundary == 1
    assert canvas.patient_frame.showBoundary == 1
    assert canvas.body_frame.showBoundary == 1
    assert canvas.frame_p2.showBoundary == 1
    assert canvas.frame.showBoundary == 0
    assert canvas.impression_frame.showBoundary == 0
    assert canvas.table_frame.showBoundary == 0

    # Logo and patient frames touch seamlessly at margin + frame_w / 2
    assert canvas.logo_frame._x2 == pytest.approx(canvas.patient_frame._x1)
    assert canvas.logo_frame._y1 == pytest.approx(canvas.patient_frame._y1)
    assert canvas.logo_frame._y2 == pytest.approx(canvas.patient_frame._y2)
    # Full-width Page 1 body frame touches header bottom
    assert canvas.body_frame._y2 == pytest.approx(canvas.logo_frame._y1)
    assert canvas.body_frame._x1 == pytest.approx(canvas.logo_frame._x1)
    assert canvas.body_frame._x2 == pytest.approx(canvas.patient_frame._x2)
    # Impression and table frames are non-overlapping inside body_frame
    assert canvas.impression_frame._x2 <= canvas.table_frame._x1
    assert canvas.impression_frame._x1 >= canvas.body_frame._x1
    assert canvas.table_frame._x2 <= canvas.body_frame._x2
    assert canvas.impression_frame._y1 >= canvas.body_frame._y1
    assert canvas.table_frame._y1 >= canvas.body_frame._y1
    assert canvas.frame._y1 >= canvas.impression_frame._y2
    assert canvas.frame._y2 <= canvas.body_frame._y2

    # 2) End-to-end PDF with canonical segmentation + attention + lr_merge=True
    rng = np.random.default_rng(7)
    volume = rng.normal(100.0, 20.0, (64, 64, 12)).astype(np.float32)
    seg_3d = np.zeros((64, 64, 12), dtype=np.uint8)
    seg_3d[20:40, 20:40, 3:8] = 1
    attention = rng.integers(0, 100, (2, 64, 64, 12), dtype=np.int16)
    attention[:, 20:40, 20:40, 4] = 900
    attention[:, 20:40, 20:40, 6] = 800
    attention[:, 20:40, 20:40, 7] = 750

    res_seg = _make_result(score=0.88, decision=True, with_img=True, with_seg=True)
    res_seg.volume = volume
    res_seg.attention = attention
    res_seg.segmentation = seg_3d
    res_seg.lr_merge = True

    pdf_seg = tmp_path / "attn_primary_seg.pdf"
    generate_report(res_seg, pdf_seg)
    pages, text = _extract_pdf_text_and_pages(pdf_seg.read_bytes())
    assert pages == 2
    assert "Top 3 highest-attention slices within primary tumour" in text
    assert "lr_merge=yes" in text
    assert "RESEARCH USE ONLY" in text

    # 3) End-to-end PDF with attention and NO segmentation
    res_noseg = _make_result(score=0.35, decision=False, with_img=False, with_seg=False)
    res_noseg.volume = volume
    res_noseg.attention = attention
    res_noseg.segmentation = None

    pdf_noseg = tmp_path / "attn_no_seg.pdf"
    generate_report(res_noseg, pdf_noseg)
    pages_ns, text_ns = _extract_pdf_text_and_pages(pdf_noseg.read_bytes())
    assert pages_ns == 2
    assert "Top 3 highest-attention slices \\(spatial order; no segmented lesion detected\\)" in text_ns or (
        "Top 3 highest-attention slices (spatial order; no segmented lesion detected)" in text_ns
    )
    assert "RESEARCH USE ONLY" in text_ns
