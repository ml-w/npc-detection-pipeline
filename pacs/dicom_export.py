"""Standards-compliant DICOM write-back builders for NPC screening results.

Generates three DICOM secondary/derived artifacts linked to the source study:
1. Encapsulated PDF clinical screening report (``1.2.840.10008.5.1.4.1.1.104.1``).
2. Secondary Capture (SC) RGB self-attention heatmap series (``1.2.840.10008.5.1.4.1.1.7``).
3. DICOM-SEG binary tumour segmentation mask (``1.2.840.10008.5.1.4.1.1.66.4``).
"""
from __future__ import annotations

import inspect
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence, Union

import numpy as np

from attention_render import (
    axial_view,
    compose_slice,
    normalize_attention,
    window_bounds,
)

if TYPE_CHECKING:
    import pydicom

DEFAULT_SERIES_PREFIX = "AI NPC Research"

SOP_CLASS_ENCAPSULATED_PDF = "1.2.840.10008.5.1.4.1.1.104.1"
SOP_CLASS_SECONDARY_CAPTURE = "1.2.840.10008.5.1.4.1.1.7"
SOP_CLASS_SEGMENTATION = "1.2.840.10008.5.1.4.1.1.66.4"
SOP_CLASS_MEDIA_STORAGE_DIRECTORY = "1.2.840.10008.1.3.10"

MANUFACTURER = "NPC Detection Pipeline"
MANUFACTURER_MODEL_NAME = "rAIdiologist"
SOFTWARE_VERSIONS = "0.2.0"
RUO_COMMENT = "Research use only; not a clinical medical device."

_INHERITED_TAGS = (
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientSex",
    "StudyInstanceUID",
    "StudyDate",
    "StudyTime",
    "AccessionNumber",
    "StudyID",
    "StudyDescription",
    "ReferringPhysicianName",
    "FrameOfReferenceUID",
)

_TYPE2_DEFAULTS = {
    "PatientName": "",
    "PatientID": "",
    "PatientBirthDate": "",
    "PatientSex": "",
    "StudyDate": "",
    "StudyTime": "",
    "AccessionNumber": "",
    "StudyID": "",
    "ReferringPhysicianName": "",
}


def _require_pydicom():
    try:
        import pydicom
        from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
        from pydicom.misc import is_dicom
        from pydicom.sequence import Sequence as DicomSequence
        from pydicom.uid import ExplicitVRLittleEndian, PYDICOM_IMPLEMENTATION_UID, generate_uid
    except ImportError as exc:
        raise ImportError(
            "pydicom>=2.4.0 is required for DICOM export. Install with `pip install -e '.[pacs]'`."
        ) from exc
    return (
        pydicom,
        Dataset,
        FileDataset,
        FileMetaDataset,
        is_dicom,
        DicomSequence,
        ExplicitVRLittleEndian,
        PYDICOM_IMPLEMENTATION_UID,
        generate_uid,
    )


def _even_pad(data: bytes) -> bytes:
    """Pad odd-length byte payloads with a trailing NUL byte for DICOM even-length VR rules."""
    return data + b"\x00" if len(data) % 2 == 1 else data


def _save_dicom(ds: "pydicom.Dataset", path: Path) -> Path:
    """Write a DICOM dataset cleanly across pydicom 2.x and 3.x."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    params = inspect.signature(ds.save_as).parameters
    if "enforce_file_format" in params:
        ds.save_as(str(path), enforce_file_format=True)
    else:
        ds.save_as(str(path), write_like_original=False)
    return path


def _slice_sort_key(ds: "pydicom.Dataset", index: int) -> tuple[int, float, int]:
    """Compute a deterministic spatial sort key for a 2D source DICOM slice."""
    ipp = getattr(ds, "ImagePositionPatient", None)
    iop = getattr(ds, "ImageOrientationPatient", None)
    if ipp is not None and len(ipp) == 3:
        pos = np.array([float(v) for v in ipp], dtype=np.float64)
        if iop is not None and len(iop) == 6:
            orient = np.array([float(v) for v in iop], dtype=np.float64)
            normal = np.cross(orient[:3], orient[3:6])
            norm = float(np.linalg.norm(normal))
            if norm > 1e-6:
                return (0, float(np.dot(pos, normal / norm)), index)
        return (0, float(pos[2]), index)

    slice_loc = getattr(ds, "SliceLocation", None)
    if slice_loc is not None:
        try:
            return (1, float(slice_loc), index)
        except (TypeError, ValueError):
            pass

    inst_num = getattr(ds, "InstanceNumber", None)
    if inst_num is not None:
        try:
            return (2, float(inst_num), index)
        except (TypeError, ValueError):
            pass

    return (3, float(index), index)


def _sort_source_datasets(datasets: Sequence["pydicom.Dataset"]) -> list["pydicom.Dataset"]:
    if not datasets:
        raise ValueError("source_datasets must not be empty.")
    indexed = list(enumerate(datasets))
    indexed.sort(key=lambda pair: _slice_sort_key(pair[1], pair[0]))
    return [ds for _, ds in indexed]


def load_source_dicoms(dicom_dir_or_files: Union[Path, Sequence[Path]]) -> list["pydicom.Dataset"]:
    """Load and spatially sort source DICOM slices from a directory, file, or sequence of files."""
    pydicom, _, _, _, is_dicom, *_ = _require_pydicom()

    candidate_paths: list[Path] = []
    if isinstance(dicom_dir_or_files, (str, Path)):
        root = Path(dicom_dir_or_files)
        if not root.exists():
            raise FileNotFoundError(f"Source DICOM path does not exist: {root}")
        if root.is_dir():
            for p in sorted(root.rglob("*")):
                if p.is_file() and not p.name.startswith("."):
                    candidate_paths.append(p)
        elif root.is_file():
            candidate_paths.append(root)
    else:
        for item in dicom_dir_or_files:
            p = Path(item)
            if not p.exists():
                raise FileNotFoundError(f"Source DICOM file does not exist: {p}")
            if p.is_file():
                candidate_paths.append(p)

    datasets: list["pydicom.Dataset"] = []
    for path in candidate_paths:
        try:
            if not is_dicom(str(path)):
                continue
            ds = pydicom.dcmread(str(path), force=False)
        except Exception:
            continue
        sop_class = str(getattr(ds, "SOPClassUID", "") or "")
        if sop_class == SOP_CLASS_MEDIA_STORAGE_DIRECTORY:
            continue
        datasets.append(ds)

    if not datasets:
        raise ValueError(f"No readable DICOM slice files found in {dicom_dir_or_files!r}.")
    return _sort_source_datasets(datasets)


def _format_series_description(series_prefix: str, suffix: str) -> str:
    prefix = (series_prefix or DEFAULT_SERIES_PREFIX).strip()
    desc = f"{prefix} - {suffix}" if prefix else suffix
    return desc[:64]


def _init_derived_dataset(
    source_ds: "pydicom.Dataset",
    *,
    sop_class_uid: str,
    modality: str,
    series_prefix: str,
    series_suffix: str,
    series_number: int,
    series_instance_uid: Optional[str] = None,
    sop_instance_uid: Optional[str] = None,
    instance_number: int = 1,
    case_id: str = "",
) -> "pydicom.Dataset":
    """Create a FileDataset inheriting Patient/Study metadata with fresh UIDs and AI-RUO tags."""
    (
        _,
        _,
        FileDataset,
        FileMetaDataset,
        _,
        _,
        ExplicitVRLittleEndian,
        PYDICOM_IMPLEMENTATION_UID,
        generate_uid,
    ) = _require_pydicom()

    sop_uid = sop_instance_uid or generate_uid()
    series_uid = series_instance_uid or generate_uid()

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = sop_class_uid
    file_meta.MediaStorageSOPInstanceUID = sop_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID

    ds = FileDataset(None, {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.SpecificCharacterSet = getattr(source_ds, "SpecificCharacterSet", "ISO_IR 192")

    for tag in _INHERITED_TAGS:
        if hasattr(source_ds, tag):
            val = getattr(source_ds, tag)
            if val is not None:
                setattr(ds, tag, val)
        elif tag in _TYPE2_DEFAULTS:
            setattr(ds, tag, _TYPE2_DEFAULTS[tag])

    if not getattr(ds, "StudyInstanceUID", None):
        ds.StudyInstanceUID = generate_uid()

    ds.SOPClassUID = sop_class_uid
    ds.SOPInstanceUID = sop_uid
    ds.SeriesInstanceUID = series_uid
    ds.Modality = modality
    ds.SeriesNumber = int(series_number)
    ds.InstanceNumber = int(instance_number)
    ds.SeriesDescription = _format_series_description(series_prefix, series_suffix)

    now = datetime.now()
    date_str = now.strftime("%Y%m%d")
    time_str = now.strftime("%H%M%S")
    ds.SeriesDate = date_str
    ds.SeriesTime = time_str
    ds.ContentDate = date_str
    ds.ContentTime = time_str
    ds.InstanceCreationDate = date_str
    ds.InstanceCreationTime = time_str

    ds.Manufacturer = MANUFACTURER
    ds.ManufacturerModelName = MANUFACTURER_MODEL_NAME
    ds.SoftwareVersions = SOFTWARE_VERSIONS
    ds.ContentDescription = RUO_COMMENT
    ds.ImageComments = f"Case {case_id} | {RUO_COMMENT}" if case_id else RUO_COMMENT
    return ds


def build_encapsulated_pdf_dcm(
    pdf_bytes: bytes,
    source_ds: "pydicom.Dataset",
    *,
    case_id: str = "",
    series_prefix: str = DEFAULT_SERIES_PREFIX,
    series_number: int = 9901,
    document_title: str = "NPC AI Screening Report (Research Use Only)",
) -> "pydicom.Dataset":
    """Wrap a PDF report byte stream into a DICOM Encapsulated PDF SOP instance."""
    if not isinstance(pdf_bytes, (bytes, bytearray)) or len(pdf_bytes) == 0:
        raise ValueError("pdf_bytes must be a non-empty bytes object.")
    raw_pdf = bytes(pdf_bytes)

    ds = _init_derived_dataset(
        source_ds,
        sop_class_uid=SOP_CLASS_ENCAPSULATED_PDF,
        modality="DOC",
        series_prefix=series_prefix,
        series_suffix="Screening Report",
        series_number=series_number,
        instance_number=1,
        case_id=case_id,
    )
    ds.ConversionType = "WSD"
    ds.BurnedInAnnotation = "YES"
    ds.MIMETypeOfEncapsulatedDocument = "application/pdf"
    ds.DocumentTitle = document_title
    ds.EncapsulatedDocumentLength = len(raw_pdf)
    ds.EncapsulatedDocument = _even_pad(raw_pdf)
    return ds


def _prepare_attention_volume(attention: np.ndarray) -> np.ndarray:
    attn = np.asarray(attention)
    if attn.ndim == 4:
        return normalize_attention(attn, mode="mean", head=0)
    if attn.ndim == 3:
        attn_f = attn.astype(np.float32)
        lo = float(np.min(attn_f))
        hi = float(np.max(attn_f))
        if hi > lo:
            return ((attn_f - lo) / (hi - lo)).astype(np.float32)
        return np.zeros(attn_f.shape, dtype=np.float32)
    raise ValueError(f"Expected 3D or 4D attention array, got {attn.ndim}D with shape {attn.shape}.")


def build_attention_sc_series(
    res: Any,
    source_datasets: Sequence["pydicom.Dataset"],
    *,
    colormap: str = "turbo",
    alpha: float = 0.5,
    threshold: tuple[int, int] = (40, 255),
    show_contour: bool = True,
    contour_color: tuple[int, int, int] = (0, 229, 255),
    series_prefix: str = DEFAULT_SERIES_PREFIX,
    series_number: int = 9902,
) -> list["pydicom.Dataset"]:
    """Render an RGB Secondary Capture DICOM series of self-attention heatmaps."""
    _, _, _, _, _, _, _, _, generate_uid = _require_pydicom()
    sorted_sources = _sort_source_datasets(source_datasets)

    volume = getattr(res, "volume", None)
    attention = getattr(res, "attention", None)
    if volume is None or attention is None:
        raise ValueError("Inference result must contain non-None 'volume' and 'attention' arrays.")

    vol = np.asarray(volume, dtype=np.float32)
    if vol.ndim != 3 or vol.shape[-1] == 0:
        raise ValueError(f"res.volume must be a non-empty 3D (H, W, S) array, got shape {vol.shape}.")

    attn_norm = _prepare_attention_volume(attention)
    if attn_norm.shape != vol.shape:
        raise ValueError(f"Attention shape {attn_norm.shape} does not match volume shape {vol.shape}.")

    seg_vol = getattr(res, "segmentation", None)
    if seg_vol is not None:
        seg_arr = np.asarray(seg_vol)
        if seg_arr.shape != vol.shape:
            seg_arr = None
    else:
        seg_arr = None

    use_contour = bool(show_contour and seg_arr is not None)
    window = window_bounds(vol)
    series_uid = generate_uid()
    case_id = str(getattr(res, "case_id", "") or "")
    n_slices = vol.shape[-1]
    sc_datasets: list["pydicom.Dataset"] = []

    for z in range(n_slices):
        # Reference axial_view directly so orientation matches compose_slice and PACS viewer.
        _ = axial_view(vol, z)
        rgb = compose_slice(
            vol,
            attn_norm,
            z,
            window,
            segmentation=seg_arr if use_contour else None,
            threshold=threshold,
            alpha=alpha,
            colormap=colormap,
            contour=use_contour,
            contour_color=contour_color,
        )
        src_idx = min(z, len(sorted_sources) - 1)
        src_ds = sorted_sources[src_idx]

        ds = _init_derived_dataset(
            src_ds,
            sop_class_uid=SOP_CLASS_SECONDARY_CAPTURE,
            modality="OT",
            series_prefix=series_prefix,
            series_suffix="Self-Attention Map",
            series_number=series_number,
            series_instance_uid=series_uid,
            instance_number=z + 1,
            case_id=case_id,
        )
        ds.ImageType = ["DERIVED", "SECONDARY"]
        ds.ConversionType = "WSD"
        ds.BurnedInAnnotation = "YES"
        ds.SamplesPerPixel = 3
        ds.PhotometricInterpretation = "RGB"
        ds.PlanarConfiguration = 0
        ds.Rows = int(rgb.shape[0])
        ds.Columns = int(rgb.shape[1])
        ds.BitsAllocated = 8
        ds.BitsStored = 8
        ds.HighBit = 7
        ds.PixelRepresentation = 0
        ds.PixelData = _even_pad(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
        sc_datasets.append(ds)

    return sc_datasets


def _extract_source_geometry(sorted_sources: Sequence["pydicom.Dataset"]):
    """Extract (rows, cols, n_slices, pixel_spacing_rc, slice_spacing, origin, iop) from sorted DICOMs."""
    first = sorted_sources[0]
    rows = int(getattr(first, "Rows", 0) or 0)
    cols = int(getattr(first, "Columns", 0) or 0)
    n_slices = len(sorted_sources)
    if rows <= 0 or cols <= 0:
        raise ValueError("Source DICOM datasets must define positive Rows and Columns.")

    raw_ps = getattr(first, "PixelSpacing", None)
    if raw_ps is not None and len(raw_ps) >= 2:
        row_sp, col_sp = float(raw_ps[0]), float(raw_ps[1])
    else:
        row_sp, col_sp = 1.0, 1.0

    raw_iop = getattr(first, "ImageOrientationPatient", None)
    if raw_iop is not None and len(raw_iop) == 6:
        iop = [float(v) for v in raw_iop]
    else:
        iop = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]

    raw_ipp0 = getattr(first, "ImagePositionPatient", None)
    if raw_ipp0 is not None and len(raw_ipp0) == 3:
        origin = [float(v) for v in raw_ipp0]
    else:
        origin = [0.0, 0.0, 0.0]

    slice_spacing = None
    if n_slices >= 2:
        ipp1 = getattr(sorted_sources[1], "ImagePositionPatient", None)
        if raw_ipp0 is not None and ipp1 is not None and len(ipp1) == 3:
            delta = np.array([float(v) for v in ipp1]) - np.array(origin)
            dist = float(np.linalg.norm(delta))
            if dist > 1e-5:
                slice_spacing = dist
    if slice_spacing is None:
        sbs = getattr(first, "SpacingBetweenSlices", None)
        st = getattr(first, "SliceThickness", None)
        if sbs is not None and float(sbs) > 0:
            slice_spacing = float(sbs)
        elif st is not None and float(st) > 0:
            slice_spacing = float(st)
        else:
            slice_spacing = 1.0

    return rows, cols, n_slices, (row_sp, col_sp), float(slice_spacing), origin, iop


def _align_mask_to_source_grid(res: Any, sorted_sources: Sequence["pydicom.Dataset"]) -> np.ndarray:
    """Align res.segmentation_image or res.segmentation onto (N, Rows, Cols) binary uint8."""
    rows, cols, n_slices, (row_sp, col_sp), slice_sp, origin, iop = _extract_source_geometry(sorted_sources)
    target_shape = (n_slices, rows, cols)

    seg_img = getattr(res, "segmentation_image", None)
    if seg_img is not None:
        import SimpleITK as sitk

        seg_bin = sitk.Cast(seg_img > 0, sitk.sitkUInt8)
        has_ipp = hasattr(sorted_sources[0], "ImagePositionPatient")
        has_iop = hasattr(sorted_sources[0], "ImageOrientationPatient")
        if has_ipp and has_iop:
            ref = sitk.Image(cols, rows, n_slices, sitk.sitkUInt8)
            ref.SetSpacing((col_sp, row_sp, slice_sp))
            ref.SetOrigin(origin)

            row_dir = np.array(iop[:3], dtype=np.float64)
            col_dir = np.array(iop[3:6], dtype=np.float64)
            if n_slices >= 2 and hasattr(sorted_sources[-1], "ImagePositionPatient"):
                ipp_last = np.array([float(v) for v in sorted_sources[-1].ImagePositionPatient], dtype=np.float64)
                span = ipp_last - np.array(origin, dtype=np.float64)
                norm = float(np.linalg.norm(span))
                z_dir = span / norm if norm > 1e-6 else np.cross(row_dir, col_dir)
            else:
                z_dir = np.cross(row_dir, col_dir)
                z_norm = float(np.linalg.norm(z_dir))
                if z_norm > 1e-6:
                    z_dir = z_dir / z_norm
                else:
                    z_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)

            direction = (
                float(row_dir[0]), float(col_dir[0]), float(z_dir[0]),
                float(row_dir[1]), float(col_dir[1]), float(z_dir[1]),
                float(row_dir[2]), float(col_dir[2]), float(z_dir[2]),
            )
            ref.SetDirection(direction)
            resampled = sitk.Resample(seg_bin, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
            mask_zyx = (sitk.GetArrayFromImage(resampled) > 0).astype(np.uint8)
        else:
            arr_zyx = (sitk.GetArrayFromImage(seg_bin) > 0).astype(np.uint8)
            if arr_zyx.shape == target_shape:
                mask_zyx = arr_zyx
            else:
                img_idx = sitk.GetImageFromArray(arr_zyx)
                ref_idx = sitk.Image(cols, rows, n_slices, sitk.sitkUInt8)
                src_size = img_idx.GetSize()
                ref_idx.SetSpacing(
                    (src_size[0] / float(cols), src_size[1] / float(rows), src_size[2] / float(n_slices))
                )
                resampled = sitk.Resample(img_idx, ref_idx, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
                mask_zyx = (sitk.GetArrayFromImage(resampled) > 0).astype(np.uint8)

        if not np.any(mask_zyx):
            raise ValueError("Empty segmentation mask")
        return mask_zyx

    seg_np = getattr(res, "segmentation", None)
    if seg_np is None:
        raise ValueError("Empty segmentation mask")

    arr = np.asarray(seg_np) > 0
    if not np.any(arr):
        raise ValueError("Empty segmentation mask")

    if arr.ndim != 3:
        raise ValueError(f"Expected 3D segmentation mask, got shape {arr.shape}.")

    if arr.shape == target_shape:
        mask_zyx = arr.astype(np.uint8)
    elif arr.shape == (rows, cols, n_slices):
        mask_zyx = np.transpose(arr, (2, 0, 1)).astype(np.uint8)
    elif arr.shape == (cols, rows, n_slices):
        mask_zyx = np.transpose(arr, (2, 1, 0)).astype(np.uint8)
    else:
        import SimpleITK as sitk

        # Assume (H, W, S) -> transpose to (S, H, W) if last dim matches slices best, then NN resample
        arr_zyx = np.transpose(arr.astype(np.uint8), (2, 0, 1))
        src_img = sitk.GetImageFromArray(arr_zyx)
        src_size = src_img.GetSize()
        ref_img = sitk.Image(cols, rows, n_slices, sitk.sitkUInt8)
        ref_img.SetSpacing(
            (src_size[0] / float(cols), src_size[1] / float(rows), src_size[2] / float(n_slices))
        )
        resampled = sitk.Resample(src_img, ref_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        mask_zyx = (sitk.GetArrayFromImage(resampled) > 0).astype(np.uint8)

    if not np.any(mask_zyx):
        raise ValueError("Empty segmentation mask")
    return mask_zyx


def _make_coded_item(DatasetCls, code_value: str, scheme: str, meaning: str):
    item = DatasetCls()
    item.CodeValue = code_value
    item.CodingSchemeDesignator = scheme
    item.CodeMeaning = meaning
    return item


def _try_build_highdicom_seg(
    mask_zyx: np.ndarray,
    sorted_sources: Sequence["pydicom.Dataset"],
    *,
    case_id: str,
    series_prefix: str,
    series_number: int,
) -> Optional["pydicom.Dataset"]:
    try:
        import highdicom as hd
    except ImportError:
        return None

    _, _, _, _, _, _, _, _, generate_uid = _require_pydicom()
    algorithm_ident = hd.AlgorithmIdentificationSequence(
        name="UNetLocTexHistDeeper",
        family=hd.sr.codes.DCM.ArtificialIntelligence,
        version=SOFTWARE_VERSIONS,
    )
    segment_desc = hd.seg.SegmentDescription(
        segment_number=1,
        segment_label="NPC Tumour (AI Research)",
        segmented_property_category=hd.sr.codes.SCT.MorphologicallyAbnormalStructure,
        segmented_property_type=hd.sr.codes.SCT.Neoplasm,
        algorithm_type=hd.seg.SegmentAlgorithmTypeValues.AUTOMATIC,
        algorithm_identification=algorithm_ident,
    )
    seg_ds = hd.seg.Segmentation(
        source_images=list(sorted_sources),
        pixel_array=mask_zyx.astype(bool),
        segmentation_type=hd.seg.SegmentationTypeValues.BINARY,
        segment_descriptions=[segment_desc],
        series_instance_uid=generate_uid(),
        series_number=int(series_number),
        sop_instance_uid=generate_uid(),
        instance_number=1,
        manufacturer=MANUFACTURER,
        manufacturer_model_name=MANUFACTURER_MODEL_NAME,
        software_versions=SOFTWARE_VERSIONS,
        device_serial_number="0001",
    )
    seg_ds.SeriesDescription = _format_series_description(series_prefix, "Tumour Segmentation")
    seg_ds.ContentLabel = "NPC_TUMOUR"
    seg_ds.ContentDescription = RUO_COMMENT
    seg_ds.ImageComments = f"Case {case_id} | {RUO_COMMENT}" if case_id else RUO_COMMENT
    return seg_ds


def build_dicom_seg(
    res: Any,
    source_datasets: Sequence["pydicom.Dataset"],
    *,
    series_prefix: str = DEFAULT_SERIES_PREFIX,
    series_number: int = 9903,
) -> "pydicom.Dataset":
    """Build a binary DICOM-SEG object aligned with the sorted source DICOM slices."""
    _, Dataset, _, _, _, DicomSequence, _, _, generate_uid = _require_pydicom()
    sorted_sources = _sort_source_datasets(source_datasets)
    mask_zyx = _align_mask_to_source_grid(res, sorted_sources)
    case_id = str(getattr(res, "case_id", "") or "")

    hd_ds = _try_build_highdicom_seg(
        mask_zyx,
        sorted_sources,
        case_id=case_id,
        series_prefix=series_prefix,
        series_number=series_number,
    )
    if hd_ds is not None:
        return hd_ds

    rows, cols, n_slices, (row_sp, col_sp), slice_sp, origin, iop = _extract_source_geometry(sorted_sources)
    first_src = sorted_sources[0]

    ds = _init_derived_dataset(
        first_src,
        sop_class_uid=SOP_CLASS_SEGMENTATION,
        modality="SEG",
        series_prefix=series_prefix,
        series_suffix="Tumour Segmentation",
        series_number=series_number,
        instance_number=1,
        case_id=case_id,
    )
    ds.ImageType = ["DERIVED", "PRIMARY"]
    ds.SegmentationType = "BINARY"
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows = rows
    ds.Columns = cols
    ds.NumberOfFrames = n_slices
    ds.BitsAllocated = 1
    ds.BitsStored = 1
    ds.HighBit = 0
    ds.PixelRepresentation = 0
    ds.LossyImageCompression = "00"
    ds.ContentLabel = "NPC_TUMOUR"
    ds.ContentCreatorName = "NPC^AI"

    # SegmentSequence (1 segment: NPC Tumour)
    seg_item = Dataset()
    seg_item.SegmentNumber = 1
    seg_item.SegmentLabel = "NPC Tumour (AI Research)"
    seg_item.SegmentDescription = "Automated NPC tumour localisation mask (Research Use Only)"
    seg_item.SegmentAlgorithmType = "AUTOMATIC"
    seg_item.SegmentAlgorithmName = "UNetLocTexHistDeeper"
    seg_item.RecommendedDisplayCIELabValue = [34885, 53485, 50164]
    seg_item.SegmentedPropertyCategoryCodeSequence = DicomSequence(
        [_make_coded_item(Dataset, "49755003", "SCT", "Morphologically Abnormal Structure")]
    )
    seg_item.SegmentedPropertyTypeCodeSequence = DicomSequence(
        [_make_coded_item(Dataset, "108369006", "SCT", "Neoplasm")]
    )
    seg_item.AnatomicRegionSequence = DicomSequence(
        [_make_coded_item(Dataset, "71836000", "SCT", "Nasopharyngeal structure")]
    )
    ds.SegmentSequence = DicomSequence([seg_item])

    # DimensionOrganizationSequence & DimensionIndexSequence
    dim_org_uid = generate_uid()
    dim_org = Dataset()
    dim_org.DimensionOrganizationUID = dim_org_uid
    ds.DimensionOrganizationSequence = DicomSequence([dim_org])

    dim_idx_1 = Dataset()
    dim_idx_1.DimensionOrganizationUID = dim_org_uid
    dim_idx_1.DimensionIndexPointer = 0x0062000B  # ReferencedSegmentNumber
    dim_idx_1.FunctionalGroupPointer = 0x0062000A  # SegmentIdentificationSequence

    dim_idx_2 = Dataset()
    dim_idx_2.DimensionOrganizationUID = dim_org_uid
    dim_idx_2.DimensionIndexPointer = 0x00200032  # ImagePositionPatient
    dim_idx_2.FunctionalGroupPointer = 0x00209113  # PlanePositionSequence
    ds.DimensionIndexSequence = DicomSequence([dim_idx_1, dim_idx_2])

    # ReferencedSeriesSequence
    ref_instances = []
    for src in sorted_sources:
        ref_inst = Dataset()
        ref_inst.ReferencedSOPClassUID = str(getattr(src, "SOPClassUID", "1.2.840.10008.5.1.4.1.1.4"))
        ref_inst.ReferencedSOPInstanceUID = str(getattr(src, "SOPInstanceUID", generate_uid()))
        ref_instances.append(ref_inst)

    ref_series = Dataset()
    ref_series.SeriesInstanceUID = str(getattr(first_src, "SeriesInstanceUID", generate_uid()))
    ref_series.ReferencedInstanceSequence = DicomSequence(ref_instances)
    ds.ReferencedSeriesSequence = DicomSequence([ref_series])

    # SharedFunctionalGroupsSequence
    pixel_measures = Dataset()
    pixel_measures.PixelSpacing = [row_sp, col_sp]
    pixel_measures.SliceThickness = slice_sp
    pixel_measures.SpacingBetweenSlices = slice_sp

    plane_orient = Dataset()
    plane_orient.ImageOrientationPatient = iop

    shared_fg = Dataset()
    shared_fg.PixelMeasuresSequence = DicomSequence([pixel_measures])
    shared_fg.PlaneOrientationSequence = DicomSequence([plane_orient])
    ds.SharedFunctionalGroupsSequence = DicomSequence([shared_fg])

    # PerFrameFunctionalGroupsSequence
    per_frame_items = []
    row_dir = np.array(iop[:3], dtype=np.float64)
    col_dir = np.array(iop[3:6], dtype=np.float64)
    normal = np.cross(row_dir, col_dir)
    norm = float(np.linalg.norm(normal))
    normal = normal / norm if norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for z, src in enumerate(sorted_sources):
        frame_fg = Dataset()

        # PlanePositionSequence
        ipp = getattr(src, "ImagePositionPatient", None)
        if ipp is not None and len(ipp) == 3:
            pos = [float(v) for v in ipp]
        else:
            pos = (np.array(origin, dtype=np.float64) + normal * (z * slice_sp)).tolist()
        plane_pos = Dataset()
        plane_pos.ImagePositionPatient = pos
        frame_fg.PlanePositionSequence = DicomSequence([plane_pos])

        # FrameContentSequence
        frame_content = Dataset()
        frame_content.DimensionIndexValues = [1, z + 1]
        frame_content.StackID = "1"
        frame_content.InStackPositionNumber = z + 1
        frame_fg.FrameContentSequence = DicomSequence([frame_content])

        # SegmentIdentificationSequence
        seg_id = Dataset()
        seg_id.ReferencedSegmentNumber = 1
        frame_fg.SegmentIdentificationSequence = DicomSequence([seg_id])

        # DerivationImageSequence
        src_img_ref = Dataset()
        src_img_ref.ReferencedSOPClassUID = str(getattr(src, "SOPClassUID", "1.2.840.10008.5.1.4.1.1.4"))
        src_img_ref.ReferencedSOPInstanceUID = str(getattr(src, "SOPInstanceUID", generate_uid()))
        purpose_code = _make_coded_item(Dataset, "121322", "DCM", "Source image for image processing operation")
        src_img_ref.PurposeOfReferenceCodeSequence = DicomSequence([purpose_code])

        deriv_item = Dataset()
        deriv_item.SourceImageSequence = DicomSequence([src_img_ref])
        deriv_item.DerivationCodeSequence = DicomSequence(
            [_make_coded_item(Dataset, "113076", "DCM", "Segmentation")]
        )
        frame_fg.DerivationImageSequence = DicomSequence([deriv_item])

        per_frame_items.append(frame_fg)

    ds.PerFrameFunctionalGroupsSequence = DicomSequence(per_frame_items)

    # Little-endian bit-packed binary PixelData (bit 0 = first pixel)
    packed = np.packbits(mask_zyx.astype(np.uint8).ravel(order="C"), bitorder="little").tobytes()
    ds.PixelData = _even_pad(packed)
    return ds


def export_result_to_dicom_dir(
    res: Any,
    source_dicoms: Union[Path, Sequence[Path], Sequence["pydicom.Dataset"]],
    output_dir: Path,
    *,
    pdf_bytes: Optional[bytes] = None,
    include_pdf: bool = True,
    include_sc: bool = True,
    include_seg: bool = True,
    series_prefix: str = DEFAULT_SERIES_PREFIX,
    colormap: str = "turbo",
) -> dict[str, list[Path]]:
    """Export PDF, SC attention series, and DICOM-SEG artifacts into output_dir/{pdf,sc,seg}."""
    pydicom, *_ = _require_pydicom()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(source_dicoms, (str, Path)):
        sorted_sources = load_source_dicoms(Path(source_dicoms))
    else:
        source_list = list(source_dicoms)
        if not source_list:
            raise ValueError("source_dicoms must not be empty.")
        if all(isinstance(item, pydicom.Dataset) for item in source_list):
            sorted_sources = _sort_source_datasets(source_list)
        else:
            sorted_sources = load_source_dicoms([Path(item) for item in source_list])

    exported: dict[str, list[Path]] = {"pdf": [], "sc": [], "seg": []}
    case_id = str(getattr(res, "case_id", "") or "")

    if include_pdf and pdf_bytes is not None:
        pdf_ds = build_encapsulated_pdf_dcm(
            pdf_bytes,
            sorted_sources[0],
            case_id=case_id,
            series_prefix=series_prefix,
        )
        exported["pdf"].append(_save_dicom(pdf_ds, output_dir / "pdf" / "report.dcm"))

    if include_sc:
        sc_datasets = build_attention_sc_series(
            res,
            sorted_sources,
            colormap=colormap,
            series_prefix=series_prefix,
        )
        for idx, sc_ds in enumerate(sc_datasets):
            exported["sc"].append(_save_dicom(sc_ds, output_dir / "sc" / f"slice_{idx:04d}.dcm"))

    if include_seg:
        try:
            seg_ds = build_dicom_seg(
                res,
                sorted_sources,
                series_prefix=series_prefix,
            )
        except ValueError:
            exported["seg"] = []
        else:
            exported["seg"].append(_save_dicom(seg_ds, output_dir / "seg" / "tumour_seg.dcm"))

    return exported
