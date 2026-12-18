"""Offline unit tests for pacs/dicom_export.py, templates, and packaging safeguards."""
from __future__ import annotations

import ipaddress
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def pydicom_mod():
    return pytest.importorskip("pydicom")


def _make_source_slice(
    pydicom,
    *,
    rows: int = 16,
    cols: int = 18,
    z_pos: float = 0.0,
    instance_number: int = 1,
    study_uid: str = "1.2.826.0.1.3680043.2.1125.100",
    series_uid: str = "1.2.826.0.1.3680043.2.1125.200",
    frame_uid: str = "1.2.826.0.1.3680043.2.1125.300",
):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, PYDICOM_IMPLEMENTATION_UID, generate_uid

    sop_uid = generate_uid()
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    fm.MediaStorageSOPInstanceUID = sop_uid
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    fm.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID

    ds = FileDataset(None, {}, file_meta=fm, preamble=b"\x00" * 128)
    ds.SOPClassUID = fm.MediaStorageSOPClassUID
    ds.SOPInstanceUID = sop_uid
    ds.Modality = "MR"
    ds.PatientName = "Doe^Jane"
    ds.PatientID = "PAT-001"
    ds.PatientBirthDate = "19800115"
    ds.PatientSex = "F"
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.FrameOfReferenceUID = frame_uid
    ds.StudyDate = "20250101"
    ds.StudyTime = "120000"
    ds.AccessionNumber = "ACC12345"
    ds.StudyID = "STUDY01"
    ds.StudyDescription = "MRI Nasopharynx"
    ds.ReferringPhysicianName = "Smith^Alex"
    ds.SeriesNumber = 5
    ds.InstanceNumber = instance_number
    ds.PixelSpacing = [0.5, 0.5]
    ds.SliceThickness = 4.0
    ds.SpacingBetweenSlices = 4.0
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.ImagePositionPatient = [0.0, 0.0, float(z_pos)]
    ds.Rows = rows
    ds.Columns = cols
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    arr = np.full((rows, cols), instance_number * 10, dtype=np.uint16)
    ds.PixelData = arr.tobytes()
    return ds


def _make_source_stack(pydicom, n_slices: int = 4, rows: int = 16, cols: int = 18):
    return [
        _make_source_slice(
            pydicom,
            rows=rows,
            cols=cols,
            z_pos=i * 4.0,
            instance_number=i + 1,
        )
        for i in range(n_slices)
    ]


def _save_dicom_raw(ds, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)
    return path


def _make_inference_result(
    *,
    rows: int = 16,
    cols: int = 18,
    n_slices: int = 4,
    with_sitk_seg: bool = True,
    empty_seg: bool = False,
):
    rng = np.random.default_rng(123)
    # Volume & attention are in (H, W, S) RAS+ layout expected by attention_render.py
    vol = rng.normal(100.0, 25.0, size=(cols, rows, n_slices)).astype(np.float32)
    attn = rng.integers(0, 1000, size=(2, cols, rows, n_slices), dtype=np.int16)

    seg_np = np.zeros((cols, rows, n_slices), dtype=np.uint8)
    if not empty_seg:
        seg_np[4:10, 5:11, 1:3] = 1

    seg_img = None
    if with_sitk_seg:
        import SimpleITK as sitk

        # Create mask on exact DICOM physical grid (Z, Y, X) == (n_slices, rows, cols)
        mask_zyx = np.zeros((n_slices, rows, cols), dtype=np.uint8)
        if not empty_seg:
            mask_zyx[1:3, 5:11, 4:12] = 1
        seg_img = sitk.GetImageFromArray(mask_zyx)
        seg_img.SetSpacing((0.5, 0.5, 4.0))
        seg_img.SetOrigin((0.0, 0.0, 0.0))
        seg_img.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))

    return SimpleNamespace(
        case_id="CASE_NPC_01",
        score=0.91,
        decision=True,
        volume=vol,
        attention=attn,
        segmentation=seg_np,
        segmentation_image=seg_img,
    )


def test_load_source_dicoms_sorts_and_skips_non_dicom(pydicom_mod, tmp_path):
    from pacs.dicom_export import load_source_dicoms

    stack = _make_source_stack(pydicom_mod, n_slices=3)
    # Write in reverse order + add a non-DICOM file
    for idx, ds in enumerate(reversed(stack)):
        _save_dicom_raw(ds, tmp_path / f"slice_{idx}.dcm")
    (tmp_path / "notes.txt").write_text("not a dicom", encoding="utf-8")

    loaded = load_source_dicoms(tmp_path)
    assert len(loaded) == 3
    z_positions = [float(ds.ImagePositionPatient[2]) for ds in loaded]
    assert z_positions == [0.0, 4.0, 8.0]


@pytest.mark.parametrize("extra_byte", [b"", b"X"], ids=["even_pdf_len", "odd_pdf_len"])
def test_build_encapsulated_pdf_dcm_round_trip(pydicom_mod, tmp_path, extra_byte):
    from pacs.dicom_export import _save_dicom, build_encapsulated_pdf_dcm

    src = _make_source_slice(pydicom_mod)
    pdf_bytes = b"%PDF-1.4\n%NPC Report Payload!\n%%EOF\n" + extra_byte
    assert len(pdf_bytes) % 2 == (1 if extra_byte else 0)

    pdf_ds = build_encapsulated_pdf_dcm(pdf_bytes, src, case_id="CASE_42")
    out_path = _save_dicom(pdf_ds, tmp_path / "report.dcm")
    rt = pydicom_mod.dcmread(str(out_path))

    assert str(rt.SOPClassUID) == "1.2.840.10008.5.1.4.1.1.104.1"
    assert rt.Modality == "DOC"
    assert rt.ConversionType == "WSD"
    assert rt.BurnedInAnnotation == "YES"
    assert rt.MIMETypeOfEncapsulatedDocument == "application/pdf"
    assert rt.PatientID == src.PatientID
    assert str(rt.PatientName) == str(src.PatientName)
    assert str(rt.StudyInstanceUID) == str(src.StudyInstanceUID)
    assert str(rt.SeriesInstanceUID) != str(src.SeriesInstanceUID)
    assert str(rt.SOPInstanceUID) != str(src.SOPInstanceUID)
    assert str(rt.SeriesDescription).startswith("AI NPC Research")
    assert "research use only" in str(rt.ImageComments).lower()
    assert "research use only" in str(rt.ContentDescription).lower()

    doc_len = int(rt.EncapsulatedDocumentLength)
    assert doc_len == len(pdf_bytes)
    assert bytes(rt.EncapsulatedDocument)[:doc_len] == pdf_bytes
    assert len(bytes(rt.EncapsulatedDocument)) % 2 == 0


def test_build_attention_sc_series_round_trip(pydicom_mod, tmp_path):
    from pacs.dicom_export import _save_dicom, build_attention_sc_series

    # Odd dimensions (rows=15, cols=17) test even-padding of RGB byte payloads
    stack = _make_source_stack(pydicom_mod, n_slices=3, rows=15, cols=17)
    res = _make_inference_result(rows=15, cols=17, n_slices=3, with_sitk_seg=False)

    sc_list = build_attention_sc_series(res, stack, colormap="turbo", show_contour=True)
    assert len(sc_list) == 3

    series_uids = {str(ds.SeriesInstanceUID) for ds in sc_list}
    sop_uids = {str(ds.SOPInstanceUID) for ds in sc_list}
    assert len(series_uids) == 1
    assert len(sop_uids) == 3
    assert next(iter(series_uids)) != str(stack[0].SeriesInstanceUID)

    for idx, ds in enumerate(sc_list):
        out_path = _save_dicom(ds, tmp_path / f"sc_{idx}.dcm")
        rt = pydicom_mod.dcmread(str(out_path))
        assert str(rt.SOPClassUID) == "1.2.840.10008.5.1.4.1.1.7"
        assert rt.Modality == "OT"
        assert rt.BurnedInAnnotation == "YES"
        assert int(rt.InstanceNumber) == idx + 1
        assert str(rt.SeriesDescription).startswith("AI NPC Research")
        assert str(rt.StudyInstanceUID) == str(stack[0].StudyInstanceUID)
        arr = rt.pixel_array
        # axial_view transposes (cols, rows) -> (rows, cols)
        assert arr.shape == (15, 17, 3)
        assert arr.dtype == np.uint8


def test_build_dicom_seg_round_trip_and_bit_unpacking(pydicom_mod, tmp_path):
    import SimpleITK as sitk
    from pacs.dicom_export import _save_dicom, build_dicom_seg

    # Odd spatial dimensions (15x17 = 255 pixels/frame) exercise bit-packing across frames
    stack = _make_source_stack(pydicom_mod, n_slices=4, rows=15, cols=17)
    res = _make_inference_result(rows=15, cols=17, n_slices=4, with_sitk_seg=True)
    expected_mask = (sitk.GetArrayFromImage(res.segmentation_image) > 0).astype(np.uint8)

    seg_ds = build_dicom_seg(res, stack)
    out_path = _save_dicom(seg_ds, tmp_path / "tumour_seg.dcm")
    rt = pydicom_mod.dcmread(str(out_path))

    assert str(rt.SOPClassUID) == "1.2.840.10008.5.1.4.1.1.66.4"
    assert rt.Modality == "SEG"
    assert rt.SegmentationType == "BINARY"
    assert str(rt.SeriesDescription).startswith("AI NPC Research")
    assert str(rt.StudyInstanceUID) == str(stack[0].StudyInstanceUID)
    assert len(rt.SegmentSequence) == 1
    assert int(rt.SegmentSequence[0].SegmentNumber) == 1
    assert len(rt.ReferencedSeriesSequence) == 1
    assert len(rt.ReferencedSeriesSequence[0].ReferencedInstanceSequence) == 4
    assert len(rt.SharedFunctionalGroupsSequence) == 1
    assert len(rt.PerFrameFunctionalGroupsSequence) == 4

    # Verify via pydicom pixel_array AND manual little-endian bit unpacking
    arr = rt.pixel_array.astype(np.uint8)
    assert arr.shape == expected_mask.shape
    assert np.array_equal(arr, expected_mask)

    n_bits = expected_mask.size
    unpacked = np.unpackbits(
        np.frombuffer(rt.PixelData, dtype=np.uint8),
        bitorder="little",
    )[:n_bits].reshape(expected_mask.shape)
    assert np.array_equal(unpacked, expected_mask)


def test_build_dicom_seg_resamples_mismatched_sitk_grid(pydicom_mod):
    import SimpleITK as sitk
    from pacs.dicom_export import build_dicom_seg

    stack = _make_source_stack(pydicom_mod, n_slices=4, rows=16, cols=16)
    # Build a coarser SimpleITK mask (spacing 1.0, 1.0, 4.0; size 8x8x4) overlapping the center
    coarse = sitk.Image(8, 8, 4, sitk.sitkUInt8)
    coarse.SetSpacing((1.0, 1.0, 4.0))
    coarse.SetOrigin((0.0, 0.0, 0.0))
    coarse[2:6, 2:6, 1:3] = 1

    res = SimpleNamespace(
        case_id="RESAMPLE_CASE",
        volume=np.zeros((16, 16, 4), dtype=np.float32),
        attention=np.zeros((1, 16, 16, 4), dtype=np.int16),
        segmentation=None,
        segmentation_image=coarse,
    )
    seg_ds = build_dicom_seg(res, stack)
    arr = seg_ds.pixel_array
    assert arr.shape == (4, 16, 16)
    assert int(arr.sum()) > 0
    assert int(arr[0].sum()) == 0
    assert int(arr[1].sum()) > 0


def test_build_dicom_seg_numpy_fallback_and_empty_raises(pydicom_mod):
    from pacs.dicom_export import build_dicom_seg

    stack = _make_source_stack(pydicom_mod, n_slices=4, rows=16, cols=18)
    res_np = _make_inference_result(rows=16, cols=18, n_slices=4, with_sitk_seg=False)
    seg_ds = build_dicom_seg(res_np, stack)
    assert seg_ds.pixel_array.shape == (4, 16, 18)
    assert int(seg_ds.pixel_array.sum()) > 0

    res_empty = _make_inference_result(
        rows=16, cols=18, n_slices=4, with_sitk_seg=True, empty_seg=True
    )
    with pytest.raises(ValueError, match="Empty segmentation mask"):
        build_dicom_seg(res_empty, stack)


def test_export_result_to_dicom_dir_full_and_empty_seg(pydicom_mod, tmp_path):
    from pacs.dicom_export import export_result_to_dicom_dir

    stack = _make_source_stack(pydicom_mod, n_slices=3, rows=16, cols=18)
    dicom_dir = tmp_path / "src_dicoms"
    for i, ds in enumerate(stack):
        _save_dicom_raw(ds, dicom_dir / f"img_{i:02d}.dcm")

    pdf_bytes = b"%PDF-1.4\n%Test\n%%EOF\n"
    res_full = _make_inference_result(rows=16, cols=18, n_slices=3, with_sitk_seg=True)
    out_full = tmp_path / "export_full"
    exported = export_result_to_dicom_dir(res_full, dicom_dir, out_full, pdf_bytes=pdf_bytes)

    assert len(exported["pdf"]) == 1 and exported["pdf"][0].exists()
    assert len(exported["sc"]) == 3 and all(p.exists() for p in exported["sc"])
    assert len(exported["seg"]) == 1 and exported["seg"][0].exists()

    # Empty segmentation mask should skip DICOM-SEG gracefully without raising
    res_empty = _make_inference_result(
        rows=16, cols=18, n_slices=3, with_sitk_seg=True, empty_seg=True
    )
    out_empty = tmp_path / "export_empty_seg"
    exported_empty = export_result_to_dicom_dir(
        res_empty, stack, out_empty, pdf_bytes=pdf_bytes
    )
    assert len(exported_empty["pdf"]) == 1
    assert len(exported_empty["sc"]) == 3
    assert exported_empty["seg"] == []


def test_pacs_example_yaml_valid_and_sanitized():
    cfg_path = REPO_ROOT / "pacs.example.yaml"
    assert cfg_path.exists()
    raw_text = cfg_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text)

    assert parsed["default_profile"] == "orthanc_research"
    profiles = parsed["profiles"]
    assert {"orthanc_research", "hospital_dimse", "dicomweb_cloud"} <= set(profiles.keys())
    for prof_name, prof in profiles.items():
        assert prof.get("allow_push") is False, f"{prof_name} must default allow_push to false"

    orthanc = profiles["orthanc_research"]
    assert orthanc["auth"]["username"] == "env:NPC_PACS_USERNAME"
    assert orthanc["auth"]["password"] == "env:NPC_PACS_PASSWORD"
    assert orthanc["http"]["verify_tls"] is True

    # Ensure zero real IPv4 addresses appear in pacs.example.yaml
    ip_matches = re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", raw_text)
    for candidate in ip_matches:
        try:
            ipaddress.ip_address(candidate)
        except ValueError:
            continue
        pytest.fail(f"Real/numeric IP address found in pacs.example.yaml: {candidate}")


def test_docker_compose_pyproject_and_gitignore_hygiene():
    compose_path = REPO_ROOT / "docker-compose.pacs-dev.yml"
    assert compose_path.exists()
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    orthanc_svc = compose["services"]["orthanc-dev"]
    assert orthanc_svc["image"] == "orthancteam/orthanc:latest"
    ports_str = " ".join(str(p) for p in orthanc_svc["ports"])
    assert "4242" in ports_str and "8042" in ports_str

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"pacs*"' in pyproject_text
    assert "pacs = [" in pyproject_text
    assert "pacs-full = [" in pyproject_text
    assert "highdicom>=0.22.0" in pyproject_text

    gitignore_lines = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    }
    for required in ("pacs.local.yaml", "*.secret.yaml", ".env", ".env.local"):
        assert required in gitignore_lines
