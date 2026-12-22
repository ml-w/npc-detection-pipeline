"""Unit and integration tests for DICOM tag-based T2w-fs series scoring & ranking."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from click.testing import CliRunner

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cli_inference
import inference_api as api
from pacs.adapters import DicomWebAdapter, DimseAdapter
from pacs.config import PacsProfile
from pacs.models import PullResult, SeriesSummary
from pacs.series_ranking import (
    SeriesRankResult,
    detect_plane_from_iop,
    rank_series,
    score_t2w_fs_series,
)


def _fake_response(status_code: int, *, json_data=None, text: str = "") -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    if json_data is not None:
        resp._content = json.dumps(json_data).encode("utf-8")
        resp.headers["Content-Type"] = "application/json"
    else:
        resp._content = text.encode("utf-8")
        resp.headers["Content-Type"] = "text/plain"
    return resp


def _write_test_dicom(
    path: Path,
    *,
    series_uid: str,
    study_uid: str,
    series_number: int,
    series_desc: str,
    iop: list[float],
    instance_number: int,
    z_pos: float,
    protocol_name: str = "",
    echo_time: float = 90.0,
    repetition_time: float = 3500.0,
    slice_thickness: float = 4.0,
    scan_options: str = "FS",
    contrast_agent: str = "",
    modality: str = "MR",
) -> None:
    import numpy as np
    import pydicom
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = MRImageStorage
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), Dataset(), file_meta=fm, preamble=b"\x00" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.Modality = modality
    ds.SeriesNumber = series_number
    ds.SeriesDescription = series_desc
    ds.ProtocolName = protocol_name or series_desc
    ds.InstanceNumber = instance_number
    ds.ImageOrientationPatient = iop
    ds.ImagePositionPatient = [0.0, 0.0, z_pos]
    ds.PixelSpacing = [0.5, 0.5]
    ds.SliceThickness = slice_thickness
    ds.EchoTime = echo_time
    ds.RepetitionTime = repetition_time
    ds.ScanningSequence = "SE"
    ds.ScanOptions = scan_options
    if contrast_agent:
        ds.ContrastBolusAgent = contrast_agent
    ds.Rows = 8
    ds.Columns = 8
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = np.full((8, 8), 100 + instance_number, dtype=np.uint16).tobytes()
    ds.save_as(str(path), write_like_original=False)


# ---------------------------------------------------------------------------
# 1. Import purity & geometry helper
# ---------------------------------------------------------------------------
class TestImportPurityAndIOP:
    def test_series_ranking_has_no_heavy_imports(self):
        code = (
            "import sys, pacs.series_ranking\n"
            "bad = [m for m in ('torch', 'SimpleITK', 'pydicom', 'numpy') if m in sys.modules]\n"
            "print(bad)\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert out.stdout.strip() == "[]"

    @pytest.mark.parametrize(
        "iop,expected",
        [
            (r"1\0\0\0\1\0", "axial"),
            ([1, 0, 0, 0, 1, 0], "axial"),
            ([1.0, 0.0, 0.0, 0.0, 0.96, 0.28], "axial"),
            (r"1\0\0\0\0\-1", "coronal"),
            ([1, 0, 0, 0, 0, 1], "coronal"),
            (r"0\1\0\0\0\-1", "sagittal"),
            ([0, 1, 0, 0, 0, 1], "sagittal"),
            # 45-degree rotated plane -> oblique
            ([1, 0, 0, 0, 0.7071, 0.7071], "oblique"),
            # Invalid / degenerate cases
            (None, "unknown"),
            ("", "unknown"),
            ([1, 0, 0], "unknown"),
            ([0, 0, 0, 0, 0, 0], "unknown"),
            ([1, 0, 0, 1, 0, 0], "unknown"),
            ("bad\\vals\\here\\1\\0\\0", "unknown"),
        ],
    )
    def test_detect_plane_from_iop(self, iop, expected):
        assert detect_plane_from_iop(iop) == expected


# ---------------------------------------------------------------------------
# 2. Core scoring rubric (Tier-1 & Tier-2)
# ---------------------------------------------------------------------------
class TestScoreT2wFsSeries:
    def test_canonical_axial_t2_mdixon_tra_tier1_and_tier2(self):
        t1 = score_t2w_fs_series({
            "Modality": "MR",
            "SeriesDescription": "sT2_FS_mDIXON_TRA",
            "NumberOfSeriesRelatedInstances": 32,
        })
        assert isinstance(t1, SeriesRankResult)
        assert 90.0 <= t1.score <= 100.0
        assert t1.tier == "recommended"
        assert t1.plane == "axial"
        assert t1.is_post_contrast is False
        assert t1.is_t2w_fs is True

        t2 = score_t2w_fs_series({
            "Modality": "MR",
            "SeriesDescription": "sT2_FS_mDIXON_TRA",
            "NumberOfSeriesRelatedInstances": 32,
            "ImageOrientationPatient": r"1\0\0\0\1\0",
            "EchoTime": 90,
            "RepetitionTime": 3500,
            "SliceThickness": 4.0,
            "ScanningSequence": "SE",
            "ScanOptions": "FS",
        })
        assert 95.0 <= t2.score <= 100.0
        assert t2.tier == "recommended"
        assert t2.plane == "axial"
        assert "Axial (IOP)" in t2.reasons
        assert "T2 physics" in t2.reasons
        assert "4.0 mm" in t2.reasons

    def test_axial_vs_coronal_vs_sagittal(self):
        ax = score_t2w_fs_series({
            "Modality": "MR",
            "SeriesDescription": "AX T2 SPIR NP",
            "NumberOfSeriesRelatedInstances": 32,
        })
        cor = score_t2w_fs_series({
            "Modality": "MR",
            "SeriesDescription": "COR T2 FS",
            "NumberOfSeriesRelatedInstances": 32,
        })
        sag = score_t2w_fs_series({
            "Modality": "MR",
            "SeriesDescription": "SAG T2 FS",
            "NumberOfSeriesRelatedInstances": 32,
        })
        assert ax.plane == "axial" and ax.tier == "recommended" and ax.score >= 90.0
        assert cor.plane == "coronal" and cor.tier == "possible" and 40.0 <= cor.score <= 60.0
        assert sag.plane == "sagittal" and sag.tier == "possible" and 40.0 <= sag.score <= 60.0
        assert ax.score > cor.score and ax.score > sag.score

    def test_coronal_with_tier2_stays_below_recommended(self):
        cor = score_t2w_fs_series({
            "Modality": "MR",
            "SeriesDescription": "COR T2 FS",
            "NumberOfSeriesRelatedInstances": 32,
            "ImageOrientationPatient": r"1\0\0\0\0\-1",
            "EchoTime": 90,
            "RepetitionTime": 3500,
            "ScanOptions": "FS",
            "ScanningSequence": "SE",
            "SliceThickness": 4.0,
        })
        assert cor.plane == "coronal"
        assert cor.score < 70.0
        assert cor.tier == "possible"

    def test_plain_axial_t2_is_possible_and_capped(self):
        plain_t1 = score_t2w_fs_series({
            "Modality": "MR",
            "SeriesDescription": "AX T2 TSE",
            "NumberOfSeriesRelatedInstances": 32,
        })
        assert plain_t1.is_t2w_fs is False
        assert plain_t1.tier == "possible"
        assert 50.0 <= plain_t1.score <= 65.0

        plain_t2 = score_t2w_fs_series({
            "Modality": "MR",
            "SeriesDescription": "AX T2 TSE",
            "BodyPartExamined": "NASOPHARYNX",
            "NumberOfSeriesRelatedInstances": 32,
            "ImageOrientationPatient": r"1\0\0\0\1\0",
            "EchoTime": 95,
            "RepetitionTime": 4000,
            "SliceThickness": 4.0,
        })
        assert plain_t2.is_t2w_fs is False
        assert plain_t2.score <= 65.0
        assert plain_t2.tier == "possible"

    def test_post_contrast_detection_and_negation_guards(self):
        for tags in [
            {"Modality": "MR", "SeriesDescription": "AX T1 +C FS", "num_instances": 32},
            {"Modality": "MR", "SeriesDescription": "T2_FS_POST_GD", "num_instances": 32},
            {
                "Modality": "MR",
                "SeriesDescription": "AX T2 FS",
                "num_instances": 32,
                "ContrastBolusAgent": "DOTAREM",
            },
        ]:
            res = score_t2w_fs_series(tags)
            assert res.is_post_contrast is True
            assert res.is_t2w_fs is False
            assert res.tier == "unlikely"
            assert res.score < 30.0
            assert "Post-contrast" in res.reasons

        for desc in [
            "T2 FS NON-CONTRAST",
            "AX T2 FS WITHOUT CONTRAST",
            "AX T2 FS PRE-CONTRAST",
            "AX T2 FS W/O CONTRAST",
        ]:
            res = score_t2w_fs_series({
                "Modality": "MR",
                "SeriesDescription": desc,
                "num_instances": 32,
            })
            assert res.is_post_contrast is False, desc
            assert res.is_t2w_fs is True, desc
            assert res.tier == "recommended", desc

    def test_dixon_variants_ranking(self):
        w = score_t2w_fs_series({"Modality": "MR", "SeriesDescription": "T2_mDIXON_TRA_W", "num_instances": 32})
        comb = score_t2w_fs_series({"Modality": "MR", "SeriesDescription": "T2_mDIXON_TRA", "num_instances": 32})
        fat = score_t2w_fs_series({"Modality": "MR", "SeriesDescription": "T2_mDIXON_F", "num_instances": 32})
        ip = score_t2w_fs_series({"Modality": "MR", "SeriesDescription": "T2_mDIXON_IP", "num_instances": 32})
        op = score_t2w_fs_series({"Modality": "MR", "SeriesDescription": "T2_mDIXON_OP", "num_instances": 32})

        assert w.is_t2w_fs is True and comb.is_t2w_fs is True
        assert w.score > comb.score
        for bad in (fat, ip, op):
            assert bad.is_t2w_fs is False
            assert bad.tier == "unlikely"
            assert bad.score < 30.0

    def test_anonymized_series_rescued_by_tier2(self):
        t1 = score_t2w_fs_series({
            "Modality": "MR",
            "SeriesDescription": "SERIES_04",
            "num_instances": 32,
        })
        assert t1.is_t2w_fs is False
        assert t1.tier == "unlikely"

        t2 = score_t2w_fs_series({
            "Modality": "MR",
            "SeriesDescription": "SERIES_04",
            "num_instances": 32,
            "ImageOrientationPatient": r"1\0\0\0\1\0",
            "EchoTime": 95,
            "RepetitionTime": 4000,
            "ScanOptions": "FS",
            "SliceThickness": 4.0,
        })
        assert t2.is_t2w_fs is True
        assert t2.plane == "axial"
        assert t2.tier == "recommended"
        assert t2.score >= 70.0

    def test_t1_physics_disqualifies_mislabeled_t2_fs(self):
        res = score_t2w_fs_series({
            "Modality": "MR",
            "SeriesDescription": "AX T2 FS",
            "num_instances": 32,
            "EchoTime": 12,
            "RepetitionTime": 550,
        })
        assert res.is_t2w_fs is False
        assert res.tier == "unlikely"
        assert "T1 physics" in res.reasons

    @pytest.mark.parametrize("mod", ["SC", "DOC", "SEG", "CT"])
    def test_non_mr_modalities_score_zero(self, mod):
        res = score_t2w_fs_series({
            "Modality": mod,
            "SeriesDescription": "AX T2 FS",
            "num_instances": 32,
        })
        assert res.score == 0.0
        assert res.tier == "unlikely"
        assert res.is_t2w_fs is False
        assert f"Non-MR ({mod})" in res.reasons

    def test_multiframe_enhanced_mr_slice_count(self):
        res = score_t2w_fs_series({
            "Modality": "MR",
            "SeriesDescription": "AX T2 FS",
            "num_instances": 1,
            "NumberOfFrames": 32,
        })
        assert "32 slices" in res.reasons
        assert "1 instance" not in res.reasons
        assert res.tier == "recommended"

    def test_word_boundary_false_positive_guards(self):
        res = score_t2w_fs_series({
            "Modality": "MR",
            "SeriesDescription": "AX T2 FS BLOCK POSTERIOR SPACE",
            "num_instances": 32,
        })
        assert res.is_post_contrast is False
        assert res.is_t2w_fs is True
        assert res.tier == "recommended"


# ---------------------------------------------------------------------------
# 3. PACS adapters: Orthanc REST Tier-2 + fallback, QIDO-RS & DIMSE Tier-1
# ---------------------------------------------------------------------------
class TestPacsAdapterRanking:
    def test_orthanc_shared_tags_enrichment_rescues_anonymized_series(self, monkeypatch):
        prof = PacsProfile(name="orth", protocol="orthanc_rest", http_url="http://127.0.0.1:8042")
        adapter = DicomWebAdapter(prof)

        def fake_request(method, url, **kwargs):
            if url.endswith("/tools/find") and kwargs["json"]["Level"] == "Series":
                return _fake_response(
                    200,
                    json_data=[
                        {
                            "ID": "sr-cor",
                            "MainDicomTags": {
                                "SeriesInstanceUID": "1.2.3.1",
                                "SeriesDescription": "COR T2 FS",
                                "SeriesNumber": "1",
                                "Modality": "MR",
                            },
                            "Instances": [f"c{i}" for i in range(32)],
                        },
                        {
                            "ID": "sr-anon",
                            "MainDicomTags": {
                                "SeriesInstanceUID": "1.2.3.5",
                                "SeriesDescription": "SERIES_04",
                                "SeriesNumber": "5",
                                "Modality": "MR",
                            },
                            "Instances": [f"a{i}" for i in range(32)],
                        },
                    ],
                )
            if "/series/sr-cor/shared-tags" in url:
                return _fake_response(200, json_data={"ImageOrientationPatient": r"1\0\0\0\0\-1"})
            if "/series/sr-anon/shared-tags" in url:
                return _fake_response(
                    200,
                    json_data={
                        "ImageOrientationPatient": r"1\0\0\0\1\0",
                        "EchoTime": "95",
                        "RepetitionTime": "4000",
                        "ScanOptions": "FS",
                        "SliceThickness": "4.0",
                    },
                )
            raise AssertionError(f"Unexpected call: {method} {url}")

        monkeypatch.setattr(adapter.session, "request", fake_request)
        series = adapter.find_series("1.2.3")
        assert [s.series_instance_uid for s in series] == ["1.2.3.5", "1.2.3.1"]
        assert series[0].plane == "axial"
        assert series[0].rank_tier == "recommended"
        assert series[0].is_t2w_fs is True
        assert series[1].plane == "coronal"

    @pytest.mark.parametrize("fail_mode", ["404", "timeout"])
    def test_orthanc_shared_tags_graceful_tier1_fallback(self, monkeypatch, fail_mode):
        prof = PacsProfile(name="orth", protocol="orthanc_rest", http_url="http://127.0.0.1:8042")
        adapter = DicomWebAdapter(prof)

        def fake_request(method, url, **kwargs):
            if url.endswith("/tools/find") and kwargs["json"]["Level"] == "Series":
                return _fake_response(
                    200,
                    json_data=[
                        {
                            "ID": "sr-cor",
                            "MainDicomTags": {
                                "SeriesInstanceUID": "1.2.3.1",
                                "SeriesDescription": "COR T2 FS",
                                "SeriesNumber": "1",
                                "Modality": "MR",
                            },
                            "Instances": [f"c{i}" for i in range(32)],
                        },
                        {
                            "ID": "sr-ax",
                            "MainDicomTags": {
                                "SeriesInstanceUID": "1.2.3.2",
                                "SeriesDescription": "AX T2 FS",
                                "SeriesNumber": "2",
                                "Modality": "MR",
                            },
                            "Instances": [f"a{i}" for i in range(32)],
                        },
                    ],
                )
            if "/shared-tags" in url:
                if fail_mode == "404":
                    return _fake_response(404, text="Not Found")
                raise requests.Timeout("timed out")
            raise AssertionError(f"Unexpected call: {method} {url}")

        monkeypatch.setattr(adapter.session, "request", fake_request)
        series = adapter.find_series("1.2.3")
        assert [s.series_instance_uid for s in series] == ["1.2.3.2", "1.2.3.1"]
        assert series[0].rank_tier == "recommended"
        assert series[0].plane == "axial"

    def test_qido_rs_tier1_sorting_no_extra_calls_and_tiebreak(self, monkeypatch):
        prof = PacsProfile(name="qido", protocol="dicomweb", http_url="http://pacs.example.test")
        adapter = DicomWebAdapter(prof)
        calls: list[str] = []

        def fake_request(method, url, **kwargs):
            calls.append(f"{method} {url}")
            return _fake_response(
                200,
                json_data=[
                    {
                        "0020000E": {"Value": ["1.2.3.10"]},
                        "00200011": {"Value": ["10"]},
                        "0008103E": {"Value": ["AX T2 FS"]},
                        "00080060": {"Value": ["MR"]},
                        "00201209": {"Value": [32]},
                    },
                    {
                        "0020000E": {"Value": ["1.2.3.2"]},
                        "00200011": {"Value": ["2"]},
                        "0008103E": {"Value": ["AX T2 FS"]},
                        "00080060": {"Value": ["MR"]},
                        "00201209": {"Value": [32]},
                    },
                    {
                        "0020000E": {"Value": ["1.2.3.1"]},
                        "00200011": {"Value": ["1"]},
                        "0008103E": {"Value": ["COR T2 FS"]},
                        "00080060": {"Value": ["MR"]},
                        "00201209": {"Value": [32]},
                    },
                ],
            )

        monkeypatch.setattr(adapter.session, "request", fake_request)
        series = adapter.find_series("1.2.3")
        assert len(calls) == 1
        assert [s.series_instance_uid for s in series] == ["1.2.3.2", "1.2.3.10", "1.2.3.1"]

    def test_dimse_tier1_sorting(self, monkeypatch):
        pytest.importorskip("pydicom")
        prof = PacsProfile(name="dm", protocol="dimse", host="127.0.0.1", dimse_port=4242, ae_title="ORTHANC")
        adapter = DimseAdapter(prof)

        class FakeAssoc:
            is_established = True

            def send_c_find(self, ds, ctx):
                yield SimpleNamespace(Status=0xFF00), SimpleNamespace(
                    SeriesInstanceUID="1.2.3.1",
                    SeriesNumber="1",
                    SeriesDescription="COR T2 FS",
                    ProtocolName="",
                    Modality="MR",
                    BodyPartExamined="",
                    NumberOfSeriesRelatedInstances=32,
                )
                yield SimpleNamespace(Status=0xFF00), SimpleNamespace(
                    SeriesInstanceUID="1.2.3.5",
                    SeriesNumber="5",
                    SeriesDescription="AX T2 FS",
                    ProtocolName="",
                    Modality="MR",
                    BodyPartExamined="",
                    NumberOfSeriesRelatedInstances=32,
                )
                yield SimpleNamespace(Status=0x0000), None

            def release(self):
                pass

        class FakeAE:
            def __init__(self, ae_title=""):
                pass

            def add_requested_context(self, ctx):
                pass

            def associate(self, host, port, ae_title=""):
                return FakeAssoc()

        monkeypatch.setattr(adapter, "_require_pynetdicom", lambda: {"AE": FakeAE, "StudyRootFind": "FIND"})
        series = adapter.find_series("1.2.3")
        assert [s.series_instance_uid for s in series] == ["1.2.3.5", "1.2.3.1"]
        assert series[0].plane == "axial"
        assert series[0].rank_tier == "recommended"


# ---------------------------------------------------------------------------
# 4. Local inference_api.list_dicom_series sorting
# ---------------------------------------------------------------------------
class TestLocalListDicomSeriesRanking:
    def test_list_dicom_series_sorts_axial_above_coronal(self, tmp_path):
        pytest.importorskip("pydicom")
        dcm_dir = tmp_path / "study"
        dcm_dir.mkdir()
        study_uid = "1.2.826.0.1.3680043.8.498.9001"

        for z_idx in range(4):
            _write_test_dicom(
                dcm_dir / f"cor_{z_idx}.dcm",
                series_uid=f"{study_uid}.1",
                study_uid=study_uid,
                series_number=1,
                series_desc="COR T2 FS",
                iop=[1.0, 0.0, 0.0, 0.0, 0.0, -1.0],
                instance_number=z_idx + 1,
                z_pos=z_idx * 4.0,
            )
            _write_test_dicom(
                dcm_dir / f"ax_{z_idx}.dcm",
                series_uid=f"{study_uid}.5",
                study_uid=study_uid,
                series_number=5,
                series_desc="AX T2 FS",
                iop=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                instance_number=z_idx + 1,
                z_pos=z_idx * 4.0,
            )

        series = api.list_dicom_series([dcm_dir], tmp_path / "scratch")
        assert len(series) == 2
        assert series[0].series_number == "5"
        assert series[0].plane == "axial"
        assert series[0].is_t2w_fs is True
        assert series[1].series_number == "1"
        assert series[1].plane == "coronal"
        assert series[0].t2w_fs_score > series[1].t2w_fs_score


# ---------------------------------------------------------------------------
# 5. CLI pacs search & pacs pull auto-selection
# ---------------------------------------------------------------------------
class TestCliSeriesRanking:
    def test_cli_pacs_search_json_and_pull_prefers_axial_non_contrast(self, tmp_path, monkeypatch):
        study_uid = "1.2.3.500"
        cor = SeriesSummary(
            study_instance_uid=study_uid,
            series_instance_uid=f"{study_uid}.1",
            series_number="1",
            series_description="COR T2 FS",
            modality="MR",
            num_instances=32,
            is_t2w_fs=True,
            t2w_fs_score=49.0,
            rank_tier="possible",
            rank_reasons=["MR", "T2w", "FS", "Coronal", "32 slices"],
            plane="coronal",
            is_post_contrast=False,
        )
        post_c = SeriesSummary(
            study_instance_uid=study_uid,
            series_instance_uid=f"{study_uid}.2",
            series_number="2",
            series_description="AX T2 FS +C",
            modality="MR",
            num_instances=32,
            is_t2w_fs=True,  # Intentionally True to verify CLI filters is_post_contrast
            t2w_fs_score=90.0,
            rank_tier="recommended",
            rank_reasons=["Post-contrast"],
            plane="axial",
            is_post_contrast=True,
        )
        ax = SeriesSummary(
            study_instance_uid=study_uid,
            series_instance_uid=f"{study_uid}.5",
            series_number="5",
            series_description="AX T2 FS",
            modality="MR",
            num_instances=32,
            is_t2w_fs=True,
            t2w_fs_score=97.0,
            rank_tier="recommended",
            rank_reasons=["MR", "T2w", "FS", "Axial", "32 slices"],
            plane="axial",
            is_post_contrast=False,
        )
        pulled_uids: list[str] = []

        class FakeClient:
            def find_series(self, uid):
                return [cor, post_c, ax]

            def pull_series(self, suid, sruid, dest_dir=None):
                pulled_uids.append(sruid)
                d = Path(dest_dir) if dest_dir else tmp_path / "eph"
                d.mkdir(parents=True, exist_ok=True)
                f = d / "im_0001.dcm"
                f.write_bytes(b"\x00" * 128 + b"DICM")
                return PullResult(
                    study_instance_uid=suid,
                    series_instance_uid=sruid,
                    dicom_dir=d,
                    files=[f],
                    ephemeral=dest_dir is None,
                )

        fake_prof = PacsProfile(name="fake", protocol="mock")
        monkeypatch.setattr(cli_inference, "_pacs_client_for", lambda name, cfg: (fake_prof, FakeClient()))

        runner = CliRunner()
        res_search = runner.invoke(cli_inference.cli, ["pacs", "search", "--study-uid", study_uid, "--json"])
        assert res_search.exit_code == 0, res_search.output
        items = json.loads(res_search.output)
        assert len(items) == 3
        for key in ("t2w_fs_score", "rank_tier", "plane", "is_post_contrast", "rank_reasons"):
            assert key in items[0]

        res_text = runner.invoke(cli_inference.cli, ["pacs", "search", "--study-uid", study_uid])
        assert res_text.exit_code == 0, res_text.output
        assert "recommended" in res_text.output
        assert "axial" in res_text.output
        assert "+C" in res_text.output

        res_pull = runner.invoke(cli_inference.cli, ["pacs", "pull", study_uid, "--json"])
        assert res_pull.exit_code == 0, res_pull.output
        assert pulled_uids == [f"{study_uid}.5"]


def test_rank_series_helper_tiebreak():
    s10 = SeriesSummary("st", "u.10", series_number="10", t2w_fs_score=80.0)
    s2 = SeriesSummary("st", "u.2", series_number="2", t2w_fs_score=80.0)
    s_alpha = SeriesSummary("st", "u.a", series_number="", t2w_fs_score=80.0)
    s_hi = SeriesSummary("st", "u.hi", series_number="99", t2w_fs_score=95.0)
    ordered = rank_series([s10, s_alpha, s2, s_hi])
    assert [s.series_instance_uid for s in ordered] == ["u.hi", "u.2", "u.10", "u.a"]
