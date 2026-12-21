"""Tests for DIXON contrast classification and Water-image extraction."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import inference_api as api  # noqa: E402
from pacs import dixon as dixon_mod  # noqa: E402
from pacs.adapters import MockPacsAdapter, _maybe_extract_dixon_water  # noqa: E402
from pacs.config import get_pacs_profile  # noqa: E402
from pacs.dixon import (  # noqa: E402
    CONTRAST_FAT,
    CONTRAST_IN_PHASE,
    CONTRAST_OUT_PHASE,
    CONTRAST_UNKNOWN,
    CONTRAST_WATER,
    classify_dixon_contrast,
    extract_dixon_water_series,
)
from pacs.models import PullResult  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers for synthetic pydicom datasets
# ---------------------------------------------------------------------------
def _write_classic_slice(
    path: Path,
    *,
    series_uid: str,
    study_uid: str,
    instance_number: int,
    z_pos: float,
    pixel_value: int,
    series_desc: str = "T2_mDIXON_TRA",
    protocol_name: str = "T2_mDIXON_TRA",
    image_type: list[str] | None = None,
    image_comments: str = "",
    philips_mr_type: str | None = None,
    philips_nested_type: str | None = None,
    shape: tuple[int, int] = (16, 16),
    iop: list[float] | None = None,
    ipp: list[float] | None = None,
) -> Path:
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

    sop_uid = generate_uid()
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = MRImageStorage
    fm.MediaStorageSOPInstanceUID = sop_uid
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    fm.ImplementationClassUID = pydicom.uid.PYDICOM_IMPLEMENTATION_UID

    ds = FileDataset(str(path), {}, file_meta=fm, preamble=b"\x00" * 128)
    ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = sop_uid
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.PatientID = "DIXON_TEST_01"
    ds.PatientName = "TEST^DIXON"
    ds.Modality = "MR"
    ds.SeriesNumber = 5
    ds.SeriesDescription = series_desc
    ds.ProtocolName = protocol_name
    ds.InstanceNumber = instance_number
    if image_type is not None:
        ds.ImageType = image_type
    if image_comments:
        ds.ImageComments = image_comments
    if philips_mr_type is not None:
        ds.add_new((0x2005, 0x1011), "CS", philips_mr_type)
    if philips_nested_type is not None:
        fg_item = Dataset()
        fg_item.add_new((0x2005, 0x1011), "CS", philips_nested_type)
        ds.add_new((0x2005, 0x140F), "SQ", Sequence([fg_item]))

    rows, cols = shape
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
    ds.SliceLocation = float(z_pos)
    ds.ImagePositionPatient = ipp if ipp is not None else [0.0, 0.0, float(z_pos)]
    ds.ImageOrientationPatient = iop if iop is not None else [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]

    arr = np.full((rows, cols), pixel_value, dtype=np.uint16)
    ds.PixelData = arr.tobytes()
    try:
        ds.save_as(str(path), enforce_file_format=True)
    except TypeError:
        ds.is_little_endian = True
        ds.is_implicit_VR = False
        ds.save_as(str(path), write_like_original=False)
    return path


def _write_enhanced_multiframe_dixon(
    path: Path,
    *,
    frame_specs: list[tuple[str, float, int]],
    series_desc: str = "T2_mDIXON_TRA",
    use_philips_private: bool = True,
    shape: tuple[int, int] = (16, 16),
) -> Path:
    """Write a synthetic Enhanced MR Image Storage DICOM.

    ``frame_specs`` is a list of ``(contrast_code, z_pos, pixel_value)``.
    """
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import EnhancedMRImageStorage, ExplicitVRLittleEndian, generate_uid

    sop_uid = generate_uid()
    series_uid = generate_uid()
    study_uid = generate_uid()
    rows, cols = shape

    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = EnhancedMRImageStorage
    fm.MediaStorageSOPInstanceUID = sop_uid
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    fm.ImplementationClassUID = pydicom.uid.PYDICOM_IMPLEMENTATION_UID

    ds = FileDataset(str(path), {}, file_meta=fm, preamble=b"\x00" * 128)
    ds.SOPClassUID = EnhancedMRImageStorage
    ds.SOPInstanceUID = sop_uid
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.PatientID = "MF_DIXON_01"
    ds.PatientName = "TEST^MULTIFRAME"
    ds.StudyDate = "20260120"
    ds.Modality = "MR"
    ds.SeriesNumber = 8
    ds.SeriesDescription = series_desc
    ds.ProtocolName = series_desc
    ds.NumberOfFrames = len(frame_specs)
    ds.Rows = rows
    ds.Columns = cols
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0

    shared = Dataset()
    orient = Dataset()
    orient.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    shared.PlaneOrientationSequence = Sequence([orient])
    pm = Dataset()
    pm.PixelSpacing = [0.75, 0.75]
    pm.SliceThickness = 3.5
    pm.SpacingBetweenSlices = 3.5
    shared.PixelMeasuresSequence = Sequence([pm])
    pvt = Dataset()
    pvt.RescaleSlope = 2.0
    pvt.RescaleIntercept = -10.0
    pvt.RescaleType = "US"
    shared.PixelValueTransformationSequence = Sequence([pvt])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])

    per_frame_items: list[Dataset] = []
    frames: list[np.ndarray] = []
    for idx, (code, z_pos, val) in enumerate(frame_specs, start=1):
        fg = Dataset()
        pos = Dataset()
        pos.ImagePositionPatient = [0.0, 0.0, float(z_pos)]
        fg.PlanePositionSequence = Sequence([pos])

        fc = Dataset()
        fc.InStackPositionNumber = idx
        fg.FrameContentSequence = Sequence([fc])

        mr_ft = Dataset()
        if use_philips_private:
            mr_ft.FrameType = ["ORIGINAL", "PRIMARY", "M", "MIXED"]
            ph = Dataset()
            ph.add_new((0x2005, 0x1011), "CS", code)
            fg.add_new((0x2005, 0x140F), "SQ", Sequence([ph]))
        else:
            mr_ft.FrameType = ["ORIGINAL", "PRIMARY", "M", code]
        fg.MRImageFrameTypeSequence = Sequence([mr_ft])
        per_frame_items.append(fg)

        frames.append(np.full((rows, cols), val, dtype=np.uint16))

    ds.PerFrameFunctionalGroupsSequence = Sequence(per_frame_items)
    ds.PixelData = np.stack(frames, axis=0).tobytes()
    try:
        ds.save_as(str(path), enforce_file_format=True)
    except TypeError:
        ds.is_little_endian = True
        ds.is_implicit_VR = False
        ds.save_as(str(path), write_like_original=False)
    return path


# ---------------------------------------------------------------------------
# 1. _is_t2w_fs recognition matrix (no pydicom required)
# ---------------------------------------------------------------------------
class TestIsT2wFsDixon:
    @pytest.mark.parametrize(
        "texts",
        [
            ("T2_mDIXON_TRA",),
            ("sT2_FS_mDIXON_TRA",),
            ("t2_tse_dixon_tra_W",),
            ("AX T2 IDEAL Water",),
            ("AX T2 IDEAL WATER",),
            ("T2W_DIXON_WATER",),
            ("T2 FLEX W",),
            ("T2_FLEX_W",),
            ("T2_mDIXON_TRA", "T2_DIXON"),
            ("T2_FAT_SAT_mDIXON",),
            # Existing standard T2w-fs sequences
            ("AX T2 TSE FS",),
            ("Axial T2W SPAIR",),
            ("T2W_SPIR",),
            ("T2 fat sat",),
            ("T2_FAT_SUPP",),
        ],
    )
    def test_positive_cases(self, texts):
        assert api._is_t2w_fs(*texts) is True

    @pytest.mark.parametrize(
        "texts",
        [
            # Explicitly non-water DIXON reconstructions
            ("T2_mDIXON_F",),
            ("T2 mDIXON F",),
            ("T2_FS_mDIXON_F",),
            ("T2_DIXON_FAT",),
            ("T2_DIXON_IP",),
            ("T2_DIXON_IN_PHASE",),
            ("T2 DIXON IN-PHASE",),
            ("T2 DIXON IN PHASE",),
            ("T2_DIXON_OP",),
            ("T2_DIXON_OPP",),
            ("T2_DIXON_OUT_PHASE",),
            ("T2 DIXON OUT-PHASE",),
            ("T2 DIXON OUT OF PHASE",),
            ("T2_DIXON_OPPOSED",),
            ("T2_DIXON_W", "T2_DIXON_FAT"),
            # Non-T2 / negated / non-FS cases
            ("T1_mDIXON_W",),
            ("T1_mDIXON_TRA",),
            ("T2FLAIR",),
            ("T2_TSE_TRA",),
            ("T2_mDIXON_TRA non-FS",),
            ("T2_DIXON no fat sat",),
            ("T2 without fat sat",),
            ("T2_TSE_non-FS",),
        ],
    )
    def test_negative_cases(self, texts):
        assert api._is_t2w_fs(*texts) is False


# ---------------------------------------------------------------------------
# 2. classify_dixon_contrast on metadata dicts (no pydicom required)
# ---------------------------------------------------------------------------
class TestClassifyDixonContrastMeta:
    @pytest.mark.parametrize(
        "meta,expected",
        [
            ({"0008|0008": r"ORIGINAL\PRIMARY\M\WATER"}, CONTRAST_WATER),
            ({"0008|0008": r"ORIGINAL\PRIMARY\M\FAT"}, CONTRAST_FAT),
            ({"0008|0008": r"ORIGINAL\PRIMARY\M\IN_PHASE"}, CONTRAST_IN_PHASE),
            ({"0008|0008": r"ORIGINAL\PRIMARY\M\IP"}, CONTRAST_IN_PHASE),
            ({"0008|0008": r"ORIGINAL\PRIMARY\M\OUT_PHASE"}, CONTRAST_OUT_PHASE),
            ({"0008|0008": r"ORIGINAL\PRIMARY\M\OP"}, CONTRAST_OUT_PHASE),
            ({"0008|0008": r"ORIGINAL\PRIMARY\M\OPPOSED"}, CONTRAST_OUT_PHASE),
            ({"2005|1011": "W"}, CONTRAST_WATER),
            ({"2005|1011": "F"}, CONTRAST_FAT),
            ({"2005|1011": "IP"}, CONTRAST_IN_PHASE),
            ({"2005|1011": "OP"}, CONTRAST_OUT_PHASE),
            ({"0008|9208": "WATER"}, CONTRAST_WATER),
            ({"0020|4000": "IDEAL Water reconstruction"}, CONTRAST_WATER),
            ({"0020|4000": "Out of phase"}, CONTRAST_OUT_PHASE),
            ({"0008|103e": "T2_mDIXON_TRA_W"}, CONTRAST_WATER),
            ({"0008|103e": "T2_mDIXON_TRA_F"}, CONTRAST_FAT),
            ({"0008|103e": "T2_DIXON_FAT_SAT"}, CONTRAST_UNKNOWN),
            ({"0008|103e": "T2_DIXON_W_F"}, CONTRAST_UNKNOWN),
            # False-positive guards (no DIXON context)
            ({"0008|0008": r"ORIGINAL\PRIMARY\M\NORM"}, CONTRAST_UNKNOWN),
            ({"0008|0008": r"ORIGINAL\PRIMARY\M_SE"}, CONTRAST_UNKNOWN),
            ({"0008|0008": r"ORIGINAL\PRIMARY\W\NORM"}, CONTRAST_UNKNOWN),
            ({"0008|0008": r"ORIGINAL\PRIMARY\F\NORM"}, CONTRAST_UNKNOWN),
        ],
    )
    def test_metadata_classification(self, meta, expected):
        assert classify_dixon_contrast(meta) == expected

    def test_single_letter_with_dixon_context(self):
        assert classify_dixon_contrast({"0008|0008": r"ORIGINAL\PRIMARY\M\W"}, dixon_context=True) == CONTRAST_WATER
        assert classify_dixon_contrast({"0008|0008": r"ORIGINAL\PRIMARY\M\F"}, dixon_context=True) == CONTRAST_FAT
        assert classify_dixon_contrast({"0008|0008": r"ORIGINAL\PRIMARY\M\W", "0008|103e": "AX T2 IDEAL"}) == CONTRAST_WATER
        assert classify_dixon_contrast({"0008|0008": r"ORIGINAL\PRIMARY\M\F", "0018|1030": "mDIXON_TRA"}) == CONTRAST_FAT


# ---------------------------------------------------------------------------
# 3. Classic multi-file DIXON extraction (Philips / Siemens / GE / anonymized / SITK fallback)
# ---------------------------------------------------------------------------
class TestClassicMultiFileDixonExtraction:
    def test_philips_mixed_series_extracts_water_only(self, tmp_path):
        pytest.importorskip("pydicom")
        in_dir = tmp_path / "philips_in"
        in_dir.mkdir()
        study_uid = "1.2.826.0.1.3680043.8.498.5001"
        series_uid = "1.2.826.0.1.3680043.8.498.5001.1"
        files: list[Path] = []
        inst = 1
        # Deliberately write slices in interleaved/reversed z order.
        for code, base_val in [("F", 500), ("W", 100), ("OP", 200), ("IP", 300)]:
            for z_idx in (3, 1, 2, 0):
                p = in_dir / f"im_{inst:04d}.dcm"
                _write_classic_slice(
                    p,
                    series_uid=series_uid,
                    study_uid=study_uid,
                    instance_number=inst,
                    z_pos=z_idx * 4.0,
                    pixel_value=base_val + z_idx * 10,
                    series_desc="sT2_FS_mDIXON_TRA",
                    image_type=["ORIGINAL", "PRIMARY", "M", "NORM"],
                    philips_mr_type=code,
                    philips_nested_type=code,
                )
                files.append(p)
                inst += 1

        out_dir = tmp_path / "water_out"
        res = extract_dixon_water_series(files, out_dir)
        assert res.extracted is True
        assert res.contrast == CONTRAST_WATER
        assert res.is_multiframe is False
        assert res.total_input_files == 16
        assert len(res.files) == 4
        assert res.output_dir == out_dir
        assert res.contrast_counts == {"water": 4, "fat": 4, "in_phase": 4, "out_phase": 4}

        img = api._read_dicom_series(res.files)
        import SimpleITK as sitk

        arr = sitk.GetArrayFromImage(img)  # (S, H, W)
        assert arr.shape == (4, 16, 16)
        for z_idx in range(4):
            assert int(arr[z_idx, 0, 0]) == 100 + z_idx * 10

    def test_siemens_and_ge_mixed_series(self, tmp_path):
        pytest.importorskip("pydicom")
        # Siemens: W / F / IP / OP in ImageType
        siemens_dir = tmp_path / "siemens"
        siemens_dir.mkdir()
        s_files = []
        inst = 1
        for tok, base_val in [("W", 110), ("F", 510), ("IP", 310), ("OP", 210)]:
            for z_idx in range(3):
                s_files.append(
                    _write_classic_slice(
                        siemens_dir / f"s_{inst:04d}.dcm",
                        series_uid="1.2.826.0.1.3680043.8.498.5002.1",
                        study_uid="1.2.826.0.1.3680043.8.498.5002",
                        instance_number=inst,
                        z_pos=z_idx * 3.0,
                        pixel_value=base_val + z_idx,
                        series_desc="t2_tse_dixon_tra",
                        image_type=["ORIGINAL", "PRIMARY", "M", tok],
                    )
                )
                inst += 1

        s_res = extract_dixon_water_series(s_files, tmp_path / "siemens_water")
        assert s_res.extracted is True and len(s_res.files) == 3
        import SimpleITK as sitk

        s_arr = sitk.GetArrayFromImage(api._read_dicom_series(s_res.files))
        assert [int(s_arr[i, 0, 0]) for i in range(3)] == [110, 111, 112]

        # GE: AX T2 IDEAL with WATER/FAT in ImageComments
        ge_dir = tmp_path / "ge"
        ge_dir.mkdir()
        g_files = []
        inst = 1
        for comment, base_val in [("WATER", 150), ("FAT", 600), ("IN_PHASE", 350), ("OUT_PHASE", 250)]:
            for z_idx in range(3):
                g_files.append(
                    _write_classic_slice(
                        ge_dir / f"g_{inst:04d}.dcm",
                        series_uid="1.2.826.0.1.3680043.8.498.5003.1",
                        study_uid="1.2.826.0.1.3680043.8.498.5003",
                        instance_number=inst,
                        z_pos=z_idx * 3.5,
                        pixel_value=base_val + z_idx,
                        series_desc="AX T2 IDEAL",
                        image_type=["ORIGINAL", "PRIMARY", "M", "NORM"],
                        image_comments=comment,
                    )
                )
                inst += 1

        g_res = extract_dixon_water_series(g_files, tmp_path / "ge_water")
        assert g_res.extracted is True and len(g_res.files) == 3
        g_arr = sitk.GetArrayFromImage(api._read_dicom_series(g_res.files))
        assert [int(g_arr[i, 0, 0]) for i in range(3)] == [150, 151, 152]

    def test_anonymized_complementary_tokens_extract_water(self, tmp_path):
        pytest.importorskip("pydicom")
        in_dir = tmp_path / "anon"
        in_dir.mkdir()
        files = []
        inst = 1
        for tok, base_val in [("W", 77), ("F", 888)]:
            for z_idx in range(3):
                files.append(
                    _write_classic_slice(
                        in_dir / f"a_{inst:04d}.dcm",
                        series_uid="1.2.826.0.1.3680043.8.498.5004.1",
                        study_uid="1.2.826.0.1.3680043.8.498.5004",
                        instance_number=inst,
                        z_pos=z_idx * 4.0,
                        pixel_value=base_val + z_idx,
                        series_desc="ANON_SERIES",
                        protocol_name="ANON_PROTO",
                        image_type=["ORIGINAL", "PRIMARY", "M", tok],
                    )
                )
                inst += 1

        res = extract_dixon_water_series(files, tmp_path / "anon_water")
        assert res.extracted is True
        assert len(res.files) == 3
        assert res.contrast_counts == {"water": 3, "fat": 3}

    def test_sitk_fallback_without_pydicom(self, tmp_path, monkeypatch):
        pytest.importorskip("pydicom")
        in_dir = tmp_path / "sitk_fb"
        in_dir.mkdir()
        files = []
        inst = 1
        for tok, base_val in [("W", 200), ("F", 700)]:
            for z_idx in (2, 0, 1):
                files.append(
                    _write_classic_slice(
                        in_dir / f"fb_{inst:04d}.dcm",
                        series_uid="1.2.826.0.1.3680043.8.498.5005.1",
                        study_uid="1.2.826.0.1.3680043.8.498.5005",
                        instance_number=inst,
                        z_pos=z_idx * 4.0,
                        pixel_value=base_val + z_idx * 5,
                        series_desc="T2_mDIXON_TRA",
                        image_type=["ORIGINAL", "PRIMARY", "M", tok],
                    )
                )
                inst += 1

        monkeypatch.setattr(dixon_mod, "_import_pydicom", lambda: None)
        res = extract_dixon_water_series(files, tmp_path / "sitk_water")
        assert res.extracted is True
        assert len(res.files) == 3
        import SimpleITK as sitk

        arr = sitk.GetArrayFromImage(api._read_dicom_series(res.files))
        assert [int(arr[i, 0, 0]) for i in range(3)] == [200, 205, 210]


# ---------------------------------------------------------------------------
# 4. Enhanced Multi-Frame MR DICOM splitting
# ---------------------------------------------------------------------------
class TestEnhancedMultiFrameDixonExtraction:
    def test_multiframe_philips_split_and_deterministic(self, tmp_path):
        pydicom = pytest.importorskip("pydicom")
        import SimpleITK as sitk
        from pydicom.uid import MRImageStorage

        specs = [
            ("F", 10.5, 900),
            ("W", 10.5, 130),
            ("F", 0.0, 800),
            ("W", 0.0, 100),
            ("W", 7.0, 120),
            ("F", 7.0, 860),
            ("W", 3.5, 110),
            ("F", 3.5, 830),
        ]
        mf_path = _write_enhanced_multiframe_dixon(
            tmp_path / "mf_dixon.dcm",
            frame_specs=specs,
            use_philips_private=True,
        )

        out1 = tmp_path / "mf_out_1"
        res1 = extract_dixon_water_series([mf_path], out1)
        assert res1.extracted is True
        assert res1.is_multiframe is True
        assert res1.contrast == CONTRAST_WATER
        assert res1.total_input_files == 1
        assert len(res1.files) == 4
        assert res1.contrast_counts == {"water": 4, "fat": 4}

        seen_sops = set()
        for f in res1.files:
            ds = pydicom.dcmread(str(f))
            assert ds.SOPClassUID == MRImageStorage
            assert ds.PatientID == "MF_DIXON_01"
            assert ds.SeriesDescription == "T2_mDIXON_TRA"
            assert float(ds.RescaleSlope) == 2.0
            assert float(ds.RescaleIntercept) == -10.0
            seen_sops.add(str(ds.SOPInstanceUID))
        assert len(seen_sops) == 4

        arr = sitk.GetArrayFromImage(api._read_dicom_series(res1.files))
        assert arr.shape == (4, 16, 16)
        # Note: SimpleITK applies RescaleSlope=2.0, RescaleIntercept=-10.0 to stored values [100, 110, 120, 130]
        assert [int(arr[i, 0, 0]) for i in range(4)] == [190, 210, 230, 250]

        # Deterministic output across repeated extractions.
        out2 = tmp_path / "mf_out_2"
        res2 = extract_dixon_water_series([mf_path], out2)
        assert api.get_series_hash(res1.files) == api.get_series_hash(res2.files)


# ---------------------------------------------------------------------------
# 5. Non-DIXON and single-contrast untouched
# ---------------------------------------------------------------------------
class TestNonDixonUntouched:
    def test_standard_t2_fs_untouched(self, tmp_path):
        pytest.importorskip("pydicom")
        in_dir = tmp_path / "std"
        in_dir.mkdir()
        files = [
            _write_classic_slice(
                in_dir / f"im_{i:03d}.dcm",
                series_uid="1.2.826.0.1.3680043.8.498.6001.1",
                study_uid="1.2.826.0.1.3680043.8.498.6001",
                instance_number=i,
                z_pos=i * 4.0,
                pixel_value=100 + i,
                series_desc="AX T2 TSE FS",
                image_type=["ORIGINAL", "PRIMARY", "M", "NORM"],
            )
            for i in range(1, 5)
        ]
        out_dir = tmp_path / "std_out"
        res = extract_dixon_water_series(files, out_dir)
        assert res.extracted is False
        assert res.files == files
        assert not out_dir.exists()

    def test_single_contrast_dixon_water_untouched(self, tmp_path):
        pytest.importorskip("pydicom")
        in_dir = tmp_path / "w_only"
        in_dir.mkdir()
        files = [
            _write_classic_slice(
                in_dir / f"im_{i:03d}.dcm",
                series_uid="1.2.826.0.1.3680043.8.498.6002.1",
                study_uid="1.2.826.0.1.3680043.8.498.6002",
                instance_number=i,
                z_pos=i * 4.0,
                pixel_value=100 + i,
                series_desc="T2_mDIXON_TRA_W",
                image_type=["ORIGINAL", "PRIMARY", "M", "W"],
            )
            for i in range(1, 5)
        ]
        out_dir = tmp_path / "w_only_out"
        res = extract_dixon_water_series(files, out_dir)
        assert res.extracted is False
        assert res.files == files
        assert not out_dir.exists()


# ---------------------------------------------------------------------------
# 6. PACS adapter post-pull integration & ephemeral cleanup
# ---------------------------------------------------------------------------
class TestPacsAdapterDixonIntegration:
    def test_mock_pull_dixon_and_ephemeral_cleanup(self, monkeypatch):
        pytest.importorskip("pydicom")
        import pacs.adapters as adapters_mod

        def fake_write(dest_path: Path, study, series, slice_idx: int) -> None:
            # 4 slices: 2 Water + 2 Fat in a single SeriesInstanceUID
            is_water = slice_idx in (1, 3)
            z_idx = 0 if slice_idx in (1, 2) else 1
            _write_classic_slice(
                dest_path,
                series_uid=series.series_instance_uid,
                study_uid=study.study_instance_uid,
                instance_number=slice_idx,
                z_pos=z_idx * 4.0,
                pixel_value=(120 + z_idx * 10) if is_water else (600 + z_idx * 10),
                series_desc="T2_mDIXON_TRA",
                image_type=["ORIGINAL", "PRIMARY", "M", "W" if is_water else "F"],
            )

        monkeypatch.setattr(adapters_mod, "_write_synthetic_dicom", fake_write)
        client = MockPacsAdapter(get_pacs_profile("mock"))
        studies = client.find_studies()
        sr = client.find_series(studies[0].study_instance_uid)[0]

        with client.pull_series(studies[0].study_instance_uid, sr.series_instance_uid) as pulled:
            assert pulled.extracted_contrast == "water"
            assert pulled.original_file_count == 4
            assert len(pulled.files) == 2
            assert pulled.dicom_dir.name == "dixon_water"
            parent_dir = pulled.dicom_dir.parent
            assert parent_dir.is_dir() and pulled.dicom_dir.is_dir()
            import SimpleITK as sitk

            arr = sitk.GetArrayFromImage(api._read_dicom_series(pulled.files))
            assert [int(arr[i, 0, 0]) for i in range(2)] == [120, 130]
            water_dir = pulled.dicom_dir

        assert not water_dir.exists()
        assert not parent_dir.exists()

    def test_mock_pull_non_dixon_keeps_defaults(self):
        pytest.importorskip("pydicom")
        client = MockPacsAdapter(get_pacs_profile("mock"))
        studies = client.find_studies()
        sr = [s for s in client.find_series(studies[0].study_instance_uid) if s.is_t2w_fs][0]
        with client.pull_series(studies[0].study_instance_uid, sr.series_instance_uid) as pulled:
            assert pulled.extracted_contrast == ""
            assert pulled.original_file_count == 0
            assert len(pulled.files) == 4

    def test_maybe_extract_idempotent(self, tmp_path):
        pr = PullResult(
            study_instance_uid="1.2.3",
            series_instance_uid="1.2.3.1",
            dicom_dir=tmp_path,
            files=[],
            extracted_contrast="water",
            original_file_count=8,
        )
        assert _maybe_extract_dixon_water(pr) is pr


# ---------------------------------------------------------------------------
# 7. inference_api.list_dicom_series integration
# ---------------------------------------------------------------------------
class TestInferenceApiListDicomSeriesDixon:
    @pytest.mark.parametrize(
        "series_desc,expected_t2w_fs",
        [
            ("T2_mDIXON_TRA", True),
            ("T1_mDIXON_TRA", False),
        ],
    )
    def test_list_dicom_series_extracts_water(self, tmp_path, series_desc, expected_t2w_fs):
        pytest.importorskip("pydicom")
        import SimpleITK as sitk

        dixon_dir = tmp_path / f"dir_{series_desc}"
        dixon_dir.mkdir()
        inst = 1
        for tok, base_val in [("W", 140), ("F", 540), ("IP", 340), ("OP", 240)]:
            for z_idx in range(4):
                _write_classic_slice(
                    dixon_dir / f"im_{inst:04d}.dcm",
                    series_uid=f"1.2.826.0.1.3680043.8.498.7001.{1 if expected_t2w_fs else 2}",
                    study_uid="1.2.826.0.1.3680043.8.498.7001",
                    instance_number=inst,
                    z_pos=z_idx * 4.0,
                    pixel_value=base_val + z_idx * 5,
                    series_desc=series_desc,
                    protocol_name=series_desc,
                    image_type=["ORIGINAL", "PRIMARY", "M", tok],
                )
                inst += 1

        series = api.list_dicom_series([dixon_dir], tmp_path / f"scratch_{series_desc}")
        assert len(series) == 1
        s = series[0]
        assert s.n_files == 4
        assert len(s.files) == 4
        assert s.is_t2w_fs is expected_t2w_fs

        arr = sitk.GetArrayFromImage(api._read_dicom_series(s.files))
        assert arr.shape == (4, 16, 16)
        assert [int(arr[i, 0, 0]) for i in range(4)] == [140, 145, 150, 155]
