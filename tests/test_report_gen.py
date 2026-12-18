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
