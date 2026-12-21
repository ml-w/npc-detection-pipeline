"""DIXON contrast classification and Water-image extraction utilities.

Supports:
1. Classic multi-file single-series DIXON (mixing Water / Fat / In-Phase / Out-of-Phase
   instances under a single ``SeriesInstanceUID``) — extracts only Water DICOM files.
2. Enhanced Multi-Frame MR DICOM (``NumberOfFrames > 1`` with
   ``PerFrameFunctionalGroupsSequence``) — splits Water frames into standalone single-frame
   ``MRImageStorage`` DICOM files readable by SimpleITK / GDCM.
3. Non-DIXON or already single-contrast series — zero-overhead no-op returning
   ``extracted=False`` with original files untouched.

Works with ``pydicom`` when available and falls back to SimpleITK metadata inspection
for classic multi-file DICOMs when ``pydicom`` is not installed.
"""
from __future__ import annotations

import hashlib
import logging
import re
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

CONTRAST_WATER = "water"
CONTRAST_FAT = "fat"
CONTRAST_IN_PHASE = "in_phase"
CONTRAST_OUT_PHASE = "out_phase"
CONTRAST_UNKNOWN = "unknown"

KNOWN_CONTRASTS = frozenset({
    CONTRAST_WATER,
    CONTRAST_FAT,
    CONTRAST_IN_PHASE,
    CONTRAST_OUT_PHASE,
})

_DIXON_CONTEXT_RE = re.compile(
    r"(?<![a-z])(m?dixon(?:xd)?|ideal|flex)(?![a-z])",
    re.IGNORECASE,
)

# Unambiguous ImageType / FrameType / ComplexImageComponent tokens.
_UNAMBIGUOUS_WATER_TOKENS = frozenset({
    "WATER",
    "WATER_ONLY",
    "WATERONLY",
    "WATER_IMAGE",
    "W_ONLY",
    "DIXON_W",
    "DIXON_WATER",
})
_UNAMBIGUOUS_FAT_TOKENS = frozenset({
    "FAT",
    "FAT_ONLY",
    "FATONLY",
    "FAT_IMAGE",
    "F_ONLY",
    "DIXON_F",
    "DIXON_FAT",
})
_UNAMBIGUOUS_IN_PHASE_TOKENS = frozenset({
    "IN_PHASE",
    "IN-PHASE",
    "IN PHASE",
    "INPHASE",
    "IN_PHASE_ONLY",
    "IP",
})
_UNAMBIGUOUS_OUT_PHASE_TOKENS = frozenset({
    "OUT_PHASE",
    "OUT-PHASE",
    "OUT PHASE",
    "OUTPHASE",
    "OUT_OF_PHASE",
    "OUT-OF-PHASE",
    "OUT OF PHASE",
    "OP",
    "OPP",
    "OPPOSED",
    "OPPOSED_PHASE",
    "OPPOSED-PHASE",
})

# Philips private (2005,1011) MRImageType mapping. Generic values ("M", "P", "R", "I") are ignored.
_PHILIPS_MR_IMAGE_TYPE_MAP: dict[str, str] = {
    "W": CONTRAST_WATER,
    "WATER": CONTRAST_WATER,
    "WATER_ONLY": CONTRAST_WATER,
    "F": CONTRAST_FAT,
    "FAT": CONTRAST_FAT,
    "FAT_ONLY": CONTRAST_FAT,
    "IP": CONTRAST_IN_PHASE,
    "IN_PHASE": CONTRAST_IN_PHASE,
    "INPHASE": CONTRAST_IN_PHASE,
    "IN": CONTRAST_IN_PHASE,
    "OP": CONTRAST_OUT_PHASE,
    "OPP": CONTRAST_OUT_PHASE,
    "OUT_PHASE": CONTRAST_OUT_PHASE,
    "OUTPHASE": CONTRAST_OUT_PHASE,
    "OPPOSED": CONTRAST_OUT_PHASE,
}

# Complementary token sets for series-wide DIXON detection when descriptions are anonymized.
_COMP_WATER_TOKENS = frozenset({"W", "WATER", "WATER_ONLY", "DIXON_W"})
_COMP_NON_WATER_TOKENS = frozenset({
    "F",
    "FAT",
    "FAT_ONLY",
    "DIXON_F",
    "IP",
    "IN_PHASE",
    "IN-PHASE",
    "INPHASE",
    "OP",
    "OPP",
    "OUT_PHASE",
    "OUT-PHASE",
    "OUT_OF_PHASE",
    "OPPOSED",
})

# Free-text patterns for ImageComments, SeriesDescription, SequenceName, ProtocolName.
_TEXT_WATER_RE = re.compile(r"(?<![a-z])water(?![a-z])", re.IGNORECASE)
_TEXT_FAT_RE = re.compile(r"(?<![a-z])fat(?![a-z]|[\s_-]?(?:sat|supp))", re.IGNORECASE)
_TEXT_IN_PHASE_RE = re.compile(r"(?<![a-z])(?:in[\s_-]?phase|ip)(?![a-z])", re.IGNORECASE)
_TEXT_OUT_PHASE_RE = re.compile(
    r"(?<![a-z])(?:out[\s_-]?(?:of[\s_-]?)?phase|opposed|op|opp)(?![a-z])",
    re.IGNORECASE,
)
_TEXT_SINGLE_W_RE = re.compile(r"(?<![a-z0-9])w(?![a-z0-9])", re.IGNORECASE)
_TEXT_SINGLE_F_RE = re.compile(r"(?<![a-z0-9])f(?![a-z0-9])", re.IGNORECASE)

_PHILIPS_MR_TYPE_TAG = (0x2005, 0x1011)
_PHILIPS_FG_SEQ_TAG = (0x2005, 0x140F)

_COPIED_MF_TAGS = (
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientSex",
    "PatientAge",
    "StudyInstanceUID",
    "StudyDate",
    "StudyTime",
    "StudyID",
    "AccessionNumber",
    "StudyDescription",
    "ReferringPhysicianName",
    "SeriesInstanceUID",
    "SeriesNumber",
    "SeriesDescription",
    "ProtocolName",
    "Modality",
    "BodyPartExamined",
    "Manufacturer",
    "ManufacturerModelName",
    "StationName",
    "InstitutionName",
    "FrameOfReferenceUID",
    "PositionReferenceIndicator",
    "EchoTime",
    "RepetitionTime",
    "FlipAngle",
    "MagneticFieldStrength",
    "ScanningSequence",
    "SequenceVariant",
    "ScanOptions",
    "MRAcquisitionType",
    "SequenceName",
)


@dataclass
class DixonExtractionResult:
    """Outcome of :func:`extract_dixon_water_series`."""

    extracted: bool
    contrast: str = ""
    files: list[Path] = field(default_factory=list)
    total_input_files: int = 0
    contrast_counts: dict[str, int] = field(default_factory=dict)
    output_dir: Optional[Path] = None
    is_multiframe: bool = False


def _import_pydicom() -> Any:
    """Return the ``pydicom`` module, or ``None`` if not installed."""
    try:
        import pydicom

        return pydicom
    except ImportError:
        return None


def _unwrap_value(val: Any) -> Any:
    """Extract ``.value`` from pydicom ``DataElement`` objects."""
    if val is None:
        return None
    if hasattr(val, "value") and hasattr(val, "tag") and hasattr(val, "VR"):
        return val.value
    return val


def _to_str(val: Any) -> str:
    val = _unwrap_value(val)
    if val is None:
        return ""
    if isinstance(val, (bytes, bytearray)):
        return bytes(val).decode("latin-1", errors="ignore").strip()
    return str(val).strip()


def _normalize_tokens(val: Any) -> list[str]:
    """Normalize a DICOM tag value into uppercase stripped string tokens."""
    val = _unwrap_value(val)
    if val is None:
        return []
    if isinstance(val, (bytes, bytearray)):
        text = bytes(val).decode("latin-1", errors="ignore")
        return [tok.strip().upper() for tok in text.split("\\") if tok.strip()]
    if isinstance(val, str):
        return [tok.strip().upper() for tok in val.split("\\") if tok.strip()]
    if isinstance(val, Iterable) and not isinstance(val, Mapping):
        tokens: list[str] = []
        for item in val:
            s = _to_str(item)
            if s:
                for tok in s.split("\\"):
                    t = tok.strip().upper()
                    if t:
                        tokens.append(t)
        return tokens
    s = _to_str(val)
    return [s.upper()] if s else []


def _get_field(obj: Any, keyword: str, tag_key: Optional[str] = None, raw_tag: Optional[tuple[int, int]] = None) -> Any:
    """Fetch a DICOM attribute/element from either a Mapping or a pydicom Dataset."""
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        for k in (keyword, tag_key, raw_tag):
            if k is not None and k in obj:
                v = obj[k]
                if v is not None:
                    return _unwrap_value(v)
        # Case-insensitive fallback for hex tag strings (e.g. "0008|103E" vs "0008|103e")
        if tag_key is not None:
            tk_lower = tag_key.lower()
            tk_upper = tag_key.upper()
            for alt in (tk_lower, tk_upper):
                if alt in obj and obj[alt] is not None:
                    return _unwrap_value(obj[alt])
        return None
    # pydicom Dataset
    if raw_tag is not None:
        try:
            elem = obj.get(raw_tag)
            if elem is not None:
                return _unwrap_value(elem)
        except Exception:
            pass
    if hasattr(obj, keyword):
        try:
            val = getattr(obj, keyword)
            if val is not None:
                return _unwrap_value(val)
        except Exception:
            pass
    if hasattr(obj, "get"):
        try:
            val = obj.get(keyword)
            if val is not None:
                return _unwrap_value(val)
        except Exception:
            pass
    return None


def _token_to_contrast(token: str, *, is_dixon: bool) -> str:
    t = token.strip().upper()
    if not t:
        return CONTRAST_UNKNOWN
    if t in _UNAMBIGUOUS_WATER_TOKENS:
        return CONTRAST_WATER
    if t in _UNAMBIGUOUS_FAT_TOKENS:
        return CONTRAST_FAT
    if t in _UNAMBIGUOUS_IN_PHASE_TOKENS:
        return CONTRAST_IN_PHASE
    if t in _UNAMBIGUOUS_OUT_PHASE_TOKENS:
        return CONTRAST_OUT_PHASE
    if is_dixon:
        if t == "W":
            return CONTRAST_WATER
        if t == "F":
            return CONTRAST_FAT
    return CONTRAST_UNKNOWN


def _tokens_to_contrast(tokens: Sequence[str], *, is_dixon: bool) -> str:
    for tok in tokens:
        c = _token_to_contrast(tok, is_dixon=is_dixon)
        if c != CONTRAST_UNKNOWN:
            return c
    return CONTRAST_UNKNOWN


def _philips_type_to_contrast(val: Any) -> str:
    for tok in _normalize_tokens(val):
        mapped = _PHILIPS_MR_IMAGE_TYPE_MAP.get(tok)
        if mapped is not None:
            return mapped
    return CONTRAST_UNKNOWN


def _text_to_contrast(text: str, *, is_dixon: bool) -> str:
    if not text:
        return CONTRAST_UNKNOWN
    found: set[str] = set()
    if _TEXT_WATER_RE.search(text):
        found.add(CONTRAST_WATER)
    if _TEXT_FAT_RE.search(text):
        found.add(CONTRAST_FAT)
    if _TEXT_IN_PHASE_RE.search(text):
        found.add(CONTRAST_IN_PHASE)
    if _TEXT_OUT_PHASE_RE.search(text):
        found.add(CONTRAST_OUT_PHASE)
    if is_dixon:
        if _TEXT_SINGLE_W_RE.search(text):
            found.add(CONTRAST_WATER)
        if _TEXT_SINGLE_F_RE.search(text):
            found.add(CONTRAST_FAT)
    if len(found) == 1:
        return next(iter(found))
    # 0 matches or multiple conflicting contrasts -> ambiguous
    return CONTRAST_UNKNOWN


def _extract_raw_type_tokens(obj: Any) -> set[str]:
    """Collect raw uppercase tokens from ``FrameType`` / ``ImageType`` (including nested sequences)."""
    tokens: set[str] = set()
    for val in (
        _get_field(obj, "FrameType", "0008|9007", (0x0008, 0x9007)),
        _get_field(obj, "ImageType", "0008|0008", (0x0008, 0x0008)),
    ):
        tokens.update(_normalize_tokens(val))
    mr_ft_seq = _get_field(obj, "MRImageFrameTypeSequence", "0018|9226", (0x0018, 0x9226))
    if isinstance(mr_ft_seq, Iterable) and not isinstance(mr_ft_seq, (str, bytes, Mapping)):
        for item in mr_ft_seq:
            ft = _get_field(item, "FrameType", "0008|9007", (0x0008, 0x9007))
            tokens.update(_normalize_tokens(ft))
            break
    philips_fg = _get_field(obj, "PhilipsFunctionalGroups", "2005|140f", _PHILIPS_FG_SEQ_TAG)
    if isinstance(philips_fg, Iterable) and not isinstance(philips_fg, (str, bytes, Mapping)):
        for item in philips_fg:
            tokens.update(_normalize_tokens(_get_field(item, "PhilipsMRImageType", "2005|1011", _PHILIPS_MR_TYPE_TAG)))
            tokens.update(_normalize_tokens(_get_field(item, "ImageType", "0008|0008", (0x0008, 0x0008))))
            tokens.update(_normalize_tokens(_get_field(item, "FrameType", "0008|9007", (0x0008, 0x9007))))
    direct_ph = _get_field(obj, "PhilipsMRImageType", "2005|1011", _PHILIPS_MR_TYPE_TAG)
    tokens.update(_normalize_tokens(direct_ph))
    return tokens


def _has_dixon_context_text(obj: Any) -> bool:
    """True if description/protocol/sequence/comments/type tags mention DIXON/mDIXON/IDEAL/FLEX."""
    parts = [
        _to_str(_get_field(obj, "SeriesDescription", "0008|103e", (0x0008, 0x103E))),
        _to_str(_get_field(obj, "ProtocolName", "0018|1030", (0x0018, 0x1030))),
        _to_str(_get_field(obj, "SequenceName", "0018|0024", (0x0018, 0x0024))),
        _to_str(_get_field(obj, "ImageComments", "0020|4000", (0x0020, 0x4000))),
        " ".join(_normalize_tokens(_get_field(obj, "ImageType", "0008|0008", (0x0008, 0x0008)))),
        " ".join(_normalize_tokens(_get_field(obj, "FrameType", "0008|9007", (0x0008, 0x9007)))),
    ]
    return bool(_DIXON_CONTEXT_RE.search(" ".join(p for p in parts if p)))


def _has_complementary_dixon_tokens(token_sets: Sequence[set[str]]) -> bool:
    """True when a series/multiframe contains both water-like and non-water DIXON contrast tokens."""
    has_water = False
    has_non_water = False
    for toks in token_sets:
        if toks & _COMP_WATER_TOKENS:
            has_water = True
        if toks & _COMP_NON_WATER_TOKENS:
            has_non_water = True
        if has_water and has_non_water:
            return True
    return False


def classify_dixon_contrast(ds_or_meta: Any, *, dixon_context: bool = False) -> str:
    """Classify a DICOM dataset or metadata mapping into a DIXON contrast label.

    Returns one of ``"water"``, ``"fat"``, ``"in_phase"``, ``"out_phase"``, or ``"unknown"``.

    Single-letter ``W`` / ``F`` tokens in ``ImageType`` / ``FrameType`` / ``ImageComments``
    are treated as DIXON contrasts only when ``dixon_context=True`` or when the metadata
    itself indicates a DIXON / mDIXON / IDEAL / FLEX sequence.
    """
    if ds_or_meta is None:
        return CONTRAST_UNKNOWN

    is_dixon = bool(dixon_context or _has_dixon_context_text(ds_or_meta))

    # 1. Philips private tags: (2005,1011) directly, then (2005,140f) functional group items.
    ph_direct = _get_field(ds_or_meta, "PhilipsMRImageType", "2005|1011", _PHILIPS_MR_TYPE_TAG)
    if ph_direct is not None:
        c = _philips_type_to_contrast(ph_direct)
        if c != CONTRAST_UNKNOWN:
            return c

    ph_seq = _get_field(ds_or_meta, "PhilipsFunctionalGroups", "2005|140f", _PHILIPS_FG_SEQ_TAG)
    if isinstance(ph_seq, Iterable) and not isinstance(ph_seq, (str, bytes, Mapping)):
        for item in ph_seq:
            ph_item = _get_field(item, "PhilipsMRImageType", "2005|1011", _PHILIPS_MR_TYPE_TAG)
            if ph_item is not None:
                c = _philips_type_to_contrast(ph_item)
                if c != CONTRAST_UNKNOWN:
                    return c
            for kw, tk, rt in (
                ("FrameType", "0008|9007", (0x0008, 0x9007)),
                ("ImageType", "0008|0008", (0x0008, 0x0008)),
            ):
                toks = _normalize_tokens(_get_field(item, kw, tk, rt))
                c = _tokens_to_contrast(toks, is_dixon=is_dixon)
                if c != CONTRAST_UNKNOWN:
                    return c

    # 2. FrameType (0008,9007), MRImageFrameTypeSequence[0].FrameType, and ImageType (0008,0008).
    mr_ft_item = None
    mr_ft_seq = _get_field(ds_or_meta, "MRImageFrameTypeSequence", "0018|9226", (0x0018, 0x9226))
    if isinstance(mr_ft_seq, Iterable) and not isinstance(mr_ft_seq, (str, bytes, Mapping)):
        for item in mr_ft_seq:
            mr_ft_item = item
            break

    ft_direct = _get_field(ds_or_meta, "FrameType", "0008|9007", (0x0008, 0x9007))
    if ft_direct is not None:
        c = _tokens_to_contrast(_normalize_tokens(ft_direct), is_dixon=is_dixon)
        if c != CONTRAST_UNKNOWN:
            return c

    if mr_ft_item is not None:
        ft_nested = _get_field(mr_ft_item, "FrameType", "0008|9007", (0x0008, 0x9007))
        if ft_nested is not None:
            c = _tokens_to_contrast(_normalize_tokens(ft_nested), is_dixon=is_dixon)
            if c != CONTRAST_UNKNOWN:
                return c

    it_val = _get_field(ds_or_meta, "ImageType", "0008|0008", (0x0008, 0x0008))
    if it_val is not None:
        c = _tokens_to_contrast(_normalize_tokens(it_val), is_dixon=is_dixon)
        if c != CONTRAST_UNKNOWN:
            return c

    # 3. ComplexImageComponent (0008,9208) (direct or inside MRImageFrameTypeSequence[0]).
    cic_val = _get_field(ds_or_meta, "ComplexImageComponent", "0008|9208", (0x0008, 0x9208))
    if cic_val is not None:
        c = _tokens_to_contrast(_normalize_tokens(cic_val), is_dixon=is_dixon)
        if c != CONTRAST_UNKNOWN:
            return c
    if mr_ft_item is not None:
        cic_nested = _get_field(mr_ft_item, "ComplexImageComponent", "0008|9208", (0x0008, 0x9208))
        if cic_nested is not None:
            c = _tokens_to_contrast(_normalize_tokens(cic_nested), is_dixon=is_dixon)
            if c != CONTRAST_UNKNOWN:
                return c

    # 4. ImageComments (0020,4000).
    comments = _to_str(_get_field(ds_or_meta, "ImageComments", "0020|4000", (0x0020, 0x4000)))
    if comments:
        c = _text_to_contrast(comments, is_dixon=is_dixon)
        if c != CONTRAST_UNKNOWN:
            return c

    # 5. SeriesDescription, SequenceName, ProtocolName (only when DIXON context is active).
    if is_dixon:
        for kw, tk, rt in (
            ("SeriesDescription", "0008|103e", (0x0008, 0x103E)),
            ("SequenceName", "0018|0024", (0x0018, 0x0024)),
            ("ProtocolName", "0018|1030", (0x0018, 0x1030)),
        ):
            txt = _to_str(_get_field(ds_or_meta, kw, tk, rt))
            if txt:
                c = _text_to_contrast(txt, is_dixon=True)
                if c != CONTRAST_UNKNOWN:
                    return c

    return CONTRAST_UNKNOWN


def _parse_floats(val: Any, expected_len: int) -> Optional[list[float]]:
    val = _unwrap_value(val)
    if val is None:
        return None
    try:
        if isinstance(val, str):
            parts = [float(x) for x in val.replace(",", "\\").split("\\") if x.strip()]
        elif isinstance(val, (bytes, bytearray)):
            s = bytes(val).decode("latin-1", errors="ignore")
            parts = [float(x) for x in s.replace(",", "\\").split("\\") if x.strip()]
        elif isinstance(val, Iterable) and not isinstance(val, Mapping):
            parts = [float(x) for x in val]
        else:
            return None
        return parts if len(parts) == expected_len else None
    except (TypeError, ValueError):
        return None


def _parse_float(val: Any) -> Optional[float]:
    val = _unwrap_value(val)
    if val is None:
        return None
    try:
        if isinstance(val, (bytes, bytearray)):
            s = bytes(val).decode("latin-1", errors="ignore").strip()
            return float(s) if s else None
        if isinstance(val, str):
            s = val.strip()
            return float(s) if s else None
        return float(val)
    except (TypeError, ValueError):
        return None


def _slice_sort_key(
    ipp: Any,
    iop: Any,
    slice_location: Any,
    instance_number: Any,
    fallback_idx: int,
) -> tuple[int, float, float, int]:
    """Deterministic spatial sort key matching DICOM slice ordering."""
    inst = _parse_float(instance_number)
    inst_val = inst if inst is not None else float(fallback_idx)
    ipp_f = _parse_floats(ipp, 3)
    iop_f = _parse_floats(iop, 6)
    if ipp_f is not None and iop_f is not None:
        r0, r1, r2, c0, c1, c2 = iop_f
        nx = r1 * c2 - r2 * c1
        ny = r2 * c0 - r0 * c2
        nz = r0 * c1 - r1 * c0
        norm = (nx * nx + ny * ny + nz * nz) ** 0.5
        if norm > 1e-6:
            proj = (ipp_f[0] * nx + ipp_f[1] * ny + ipp_f[2] * nz) / norm
            return (0, float(proj), inst_val, fallback_idx)
    if ipp_f is not None:
        return (1, float(ipp_f[2]), inst_val, fallback_idx)
    sl = _parse_float(slice_location)
    if sl is not None:
        return (2, float(sl), inst_val, fallback_idx)
    if inst is not None:
        return (3, float(inst), 0.0, fallback_idx)
    return (4, 0.0, 0.0, fallback_idx)


def _fg_get(frame_fg: Any, shared_fg: Any, ds: Any, seq_name: str, attr_name: str) -> Any:
    """Lookup a functional-group attribute: per-frame -> shared -> top-level dataset."""
    for group in (frame_fg, shared_fg):
        if group is None:
            continue
        seq = getattr(group, seq_name, None)
        if seq and len(seq) > 0:
            item = seq[0]
            val = getattr(item, attr_name, None)
            if val is not None:
                return _unwrap_value(val)
    if ds is not None:
        val = getattr(ds, attr_name, None)
        if val is not None:
            return _unwrap_value(val)
    return None


def _build_frame_meta(frame_fg: Any, shared_fg: Any, ds: Any) -> dict[str, Any]:
    """Build a metadata dict for one Enhanced Multi-Frame MR frame."""
    meta: dict[str, Any] = {}

    ft = _fg_get(frame_fg, shared_fg, None, "MRImageFrameTypeSequence", "FrameType")
    if ft is not None:
        meta["FrameType"] = ft
    cic = _fg_get(frame_fg, shared_fg, None, "MRImageFrameTypeSequence", "ComplexImageComponent")
    if cic is not None:
        meta["ComplexImageComponent"] = cic

    # Philips private (2005,1011) and (2005,140f) on per-frame then shared functional group.
    for group in (frame_fg, shared_fg, ds):
        if group is None:
            continue
        if _PHILIPS_MR_TYPE_TAG not in meta:
            elem = group.get(_PHILIPS_MR_TYPE_TAG)
            if elem is not None:
                meta[_PHILIPS_MR_TYPE_TAG] = _unwrap_value(elem)
        if _PHILIPS_FG_SEQ_TAG not in meta:
            elem = group.get(_PHILIPS_FG_SEQ_TAG)
            if elem is not None:
                meta[_PHILIPS_FG_SEQ_TAG] = _unwrap_value(elem)

    # Top-level tags for DIXON context detection (lower priority than per-frame tags).
    for kw in ("SeriesDescription", "ProtocolName", "SequenceName", "ImageType", "ImageComments"):
        val = getattr(ds, kw, None)
        if val is not None:
            meta[kw] = _unwrap_value(val)

    return meta


def _extract_multiframe_dixon_water(
    mf_path: Path,
    out_dir: Path,
    *,
    total_input_files: int,
    original_files: list[Path],
    pydicom: Any,
) -> DixonExtractionResult:
    """Split Water frames from an Enhanced Multi-Frame MR DICOM into single-frame MR files."""
    import numpy as np
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, PYDICOM_IMPLEMENTATION_UID

    ds = pydicom.dcmread(str(mf_path))
    n_frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
    per_frame_seq = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
    if n_frames <= 1 or not per_frame_seq or len(per_frame_seq) != n_frames:
        return DixonExtractionResult(
            extracted=False,
            files=original_files,
            total_input_files=total_input_files,
            is_multiframe=True,
        )

    shared_seq = getattr(ds, "SharedFunctionalGroupsSequence", None)
    shared_fg = shared_seq[0] if shared_seq and len(shared_seq) > 0 else None

    frame_metas = [_build_frame_meta(per_frame_seq[i], shared_fg, ds) for i in range(n_frames)]
    frame_token_sets = [_extract_raw_type_tokens(m) for m in frame_metas]
    is_dixon_ctx = _has_dixon_context_text(ds) or _has_complementary_dixon_tokens(frame_token_sets)

    contrast_counts: dict[str, int] = {}
    water_indices: list[int] = []
    for i, fm in enumerate(frame_metas):
        contrast = classify_dixon_contrast(fm, dixon_context=is_dixon_ctx)
        contrast_counts[contrast] = contrast_counts.get(contrast, 0) + 1
        if contrast == CONTRAST_WATER:
            water_indices.append(i)

    known_contrasts = {k for k, v in contrast_counts.items() if k in KNOWN_CONTRASTS and v > 0}
    if len(known_contrasts) < 2 or len(water_indices) < 2:
        return DixonExtractionResult(
            extracted=False,
            files=original_files,
            total_input_files=total_input_files,
            contrast_counts=contrast_counts,
            is_multiframe=True,
        )

    pixel_array = ds.pixel_array
    if pixel_array.ndim < 3 or pixel_array.shape[0] != n_frames:
        logger.warning(
            "Enhanced multi-frame pixel array shape %s does not match NumberOfFrames=%d for %s",
            pixel_array.shape,
            n_frames,
            mf_path,
        )
        return DixonExtractionResult(
            extracted=False,
            files=original_files,
            total_input_files=total_input_files,
            contrast_counts=contrast_counts,
            is_multiframe=True,
        )

    # Sort water frames deterministically by slice position.
    sortable: list[tuple[tuple[int, float, float, int], int]] = []
    for fi in water_indices:
        fg = per_frame_seq[fi]
        ipp = _fg_get(fg, shared_fg, ds, "PlanePositionSequence", "ImagePositionPatient")
        iop = _fg_get(fg, shared_fg, ds, "PlaneOrientationSequence", "ImageOrientationPatient")
        in_stack = _fg_get(fg, shared_fg, None, "FrameContentSequence", "InStackPositionNumber")
        key = _slice_sort_key(ipp, iop, None, in_stack, fi)
        sortable.append((key, fi))
    sortable.sort(key=lambda item: item[0])

    out_dir.mkdir(parents=True, exist_ok=True)
    src_sop = str(getattr(ds, "SOPInstanceUID", "") or mf_path.name)
    samples_per_pixel = int(getattr(ds, "SamplesPerPixel", 1) or 1)
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2") or "MONOCHROME2")
    src_bits_stored = getattr(ds, "BitsStored", None)

    water_files: list[Path] = []
    for out_idx, (_, fi) in enumerate(sortable, start=1):
        fg = per_frame_seq[fi]
        frame_arr = np.ascontiguousarray(pixel_array[fi])
        digest = hashlib.sha256(f"{src_sop}:{fi}:{out_idx}".encode("utf-8")).digest()[:16]
        new_sop_uid = f"2.25.{int.from_bytes(digest, 'big')}"

        out_path = out_dir / f"water_{out_idx:05d}.dcm"
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = MRImageStorage
        file_meta.MediaStorageSOPInstanceUID = new_sop_uid
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID

        out_ds = FileDataset(str(out_path), {}, file_meta=file_meta, preamble=b"\x00" * 128)
        for tag_name in _COPIED_MF_TAGS:
            if tag_name in ds:
                setattr(out_ds, tag_name, ds[tag_name].value)

        out_ds.SOPClassUID = MRImageStorage
        out_ds.SOPInstanceUID = new_sop_uid
        out_ds.Modality = str(getattr(ds, "Modality", "MR") or "MR")
        out_ds.InstanceNumber = out_idx

        ft_raw = _fg_get(fg, shared_fg, None, "MRImageFrameTypeSequence", "FrameType")
        if ft_raw is not None:
            ft_list = [str(x).strip() for x in (ft_raw if not isinstance(ft_raw, str) else ft_raw.split("\\")) if str(x).strip()]
            if not any(tok.upper() in _UNAMBIGUOUS_WATER_TOKENS for tok in ft_list):
                ft_list.append("WATER")
            out_ds.ImageType = ft_list
        else:
            out_ds.ImageType = ["DERIVED", "PRIMARY", "M", "WATER"]

        ipp = _fg_get(fg, shared_fg, ds, "PlanePositionSequence", "ImagePositionPatient")
        if ipp is not None:
            out_ds.ImagePositionPatient = [float(x) for x in ipp]
        iop = _fg_get(fg, shared_fg, ds, "PlaneOrientationSequence", "ImageOrientationPatient")
        if iop is not None:
            out_ds.ImageOrientationPatient = [float(x) for x in iop]
        ps = _fg_get(fg, shared_fg, ds, "PixelMeasuresSequence", "PixelSpacing")
        if ps is not None:
            out_ds.PixelSpacing = [float(x) for x in ps]
        st = _fg_get(fg, shared_fg, ds, "PixelMeasuresSequence", "SliceThickness")
        if st is not None:
            out_ds.SliceThickness = float(st)
        sbs = _fg_get(fg, shared_fg, ds, "PixelMeasuresSequence", "SpacingBetweenSlices")
        if sbs is not None:
            out_ds.SpacingBetweenSlices = float(sbs)
        rs = _fg_get(fg, shared_fg, ds, "PixelValueTransformationSequence", "RescaleSlope")
        if rs is not None:
            out_ds.RescaleSlope = float(rs)
        ri = _fg_get(fg, shared_fg, ds, "PixelValueTransformationSequence", "RescaleIntercept")
        if ri is not None:
            out_ds.RescaleIntercept = float(ri)
        rt = _fg_get(fg, shared_fg, ds, "PixelValueTransformationSequence", "RescaleType")
        if rt is not None:
            out_ds.RescaleType = str(rt)
        wc = _fg_get(fg, shared_fg, ds, "FrameVOILUTSequence", "WindowCenter")
        if wc is not None:
            out_ds.WindowCenter = wc
        ww = _fg_get(fg, shared_fg, ds, "FrameVOILUTSequence", "WindowWidth")
        if ww is not None:
            out_ds.WindowWidth = ww

        out_ds.Rows = int(frame_arr.shape[0])
        out_ds.Columns = int(frame_arr.shape[1])
        out_ds.SamplesPerPixel = samples_per_pixel
        out_ds.PhotometricInterpretation = photometric

        bits_allocated = int(frame_arr.dtype.itemsize * 8)
        pixel_repr = 1 if np.issubdtype(frame_arr.dtype, np.signedinteger) else 0
        bits_stored = bits_allocated
        if src_bits_stored is not None:
            try:
                cand = int(src_bits_stored)
                if 1 <= cand <= bits_allocated:
                    bits_stored = cand
            except (TypeError, ValueError):
                pass
        out_ds.BitsAllocated = bits_allocated
        out_ds.BitsStored = bits_stored
        out_ds.HighBit = bits_stored - 1
        out_ds.PixelRepresentation = pixel_repr
        out_ds.PixelData = frame_arr.tobytes()

        try:
            out_ds.save_as(str(out_path), enforce_file_format=True)
        except TypeError:
            # pydicom 2.x compatibility
            out_ds.is_little_endian = True
            out_ds.is_implicit_VR = False
            out_ds.save_as(str(out_path), write_like_original=False)
        water_files.append(out_path)

    return DixonExtractionResult(
        extracted=True,
        contrast=CONTRAST_WATER,
        files=water_files,
        total_input_files=total_input_files,
        contrast_counts=contrast_counts,
        output_dir=out_dir,
        is_multiframe=True,
    )


def _extract_with_pydicom(file_list: list[Path], out_dir: Path, pydicom: Any) -> DixonExtractionResult:
    """Case 1 & Case 2 extraction using ``pydicom``."""
    headers: list[tuple[Path, Any, int]] = []
    for idx, p in enumerate(file_list):
        ds = None
        try:
            ds = pydicom.dcmread(str(p), stop_before_pixels=True)
        except Exception:
            try:
                ds = pydicom.dcmread(str(p), stop_before_pixels=True, force=True)
            except Exception:
                continue
        # Skip non-DICOM / magic-only dummy files that carry no useful header metadata.
        if not any(
            k in ds
            for k in (
                "SOPClassUID",
                "SeriesInstanceUID",
                "ImageType",
                "Rows",
                "NumberOfFrames",
                "PerFrameFunctionalGroupsSequence",
            )
        ):
            continue
        headers.append((p, ds, idx))

    if not headers:
        return DixonExtractionResult(
            extracted=False,
            files=file_list,
            total_input_files=len(file_list),
        )

    # Case 2: Enhanced Multi-Frame MR DICOM.
    for p, ds, _ in headers:
        try:
            n_frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
        except (TypeError, ValueError):
            n_frames = 1
        if n_frames > 1 and "PerFrameFunctionalGroupsSequence" in ds:
            return _extract_multiframe_dixon_water(
                p,
                out_dir,
                total_input_files=len(file_list),
                original_files=file_list,
                pydicom=pydicom,
            )

    # Case 1: Classic multi-file single-series DIXON.
    series_uids = {
        str(getattr(ds, "SeriesInstanceUID", "") or "").strip()
        for _, ds, _ in headers
    }
    series_uids.discard("")
    if len(series_uids) > 1:
        return DixonExtractionResult(
            extracted=False,
            files=file_list,
            total_input_files=len(file_list),
        )

    token_sets = [_extract_raw_type_tokens(ds) for _, ds, _ in headers]
    series_dixon_ctx = any(_has_dixon_context_text(ds) for _, ds, _ in headers) or _has_complementary_dixon_tokens(
        token_sets
    )

    contrast_counts: dict[str, int] = {}
    water_entries: list[tuple[Path, Any, int]] = []
    for p, ds, idx in headers:
        contrast = classify_dixon_contrast(ds, dixon_context=series_dixon_ctx)
        contrast_counts[contrast] = contrast_counts.get(contrast, 0) + 1
        if contrast == CONTRAST_WATER:
            water_entries.append((p, ds, idx))

    known_contrasts = {k for k, v in contrast_counts.items() if k in KNOWN_CONTRASTS and v > 0}
    if len(known_contrasts) < 2 or not water_entries:
        return DixonExtractionResult(
            extracted=False,
            files=file_list,
            total_input_files=len(file_list),
            contrast_counts=contrast_counts,
        )

    water_entries.sort(
        key=lambda item: _slice_sort_key(
            getattr(item[1], "ImagePositionPatient", None),
            getattr(item[1], "ImageOrientationPatient", None),
            getattr(item[1], "SliceLocation", None),
            getattr(item[1], "InstanceNumber", None),
            item[2],
        )
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    water_files: list[Path] = []
    for out_idx, (src, _, _) in enumerate(water_entries, start=1):
        dst = out_dir / f"water_{out_idx:05d}.dcm"
        shutil.copy2(src, dst)
        water_files.append(dst)

    return DixonExtractionResult(
        extracted=True,
        contrast=CONTRAST_WATER,
        files=water_files,
        total_input_files=len(file_list),
        contrast_counts=contrast_counts,
        output_dir=out_dir,
        is_multiframe=False,
    )


def _extract_with_sitk(file_list: list[Path], out_dir: Path) -> DixonExtractionResult:
    """Fallback classic multi-file extraction using SimpleITK metadata inspection."""
    try:
        import SimpleITK as sitk
    except ImportError:
        return DixonExtractionResult(
            extracted=False,
            files=file_list,
            total_input_files=len(file_list),
        )

    tag_keys = (
        "0008|0008",
        "0008|103e",
        "0018|1030",
        "0018|0024",
        "0008|9208",
        "0020|4000",
        "2005|1011",
        "0020|000e",
        "0020|0032",
        "0020|0037",
        "0020|1041",
        "0020|0013",
    )

    headers: list[tuple[Path, dict[str, str], int]] = []
    for idx, p in enumerate(file_list):
        try:
            reader = sitk.ImageFileReader()
            reader.SetFileName(str(p))
            reader.LoadPrivateTagsOn()
            reader.ReadImageInformation()
        except (RuntimeError, OSError):
            continue
        meta: dict[str, str] = {}
        for k in tag_keys:
            if reader.HasMetaDataKey(k):
                meta[k] = reader.GetMetaData(k).strip()
            else:
                ku = k.upper()
                if reader.HasMetaDataKey(ku):
                    meta[k] = reader.GetMetaData(ku).strip()
        if meta:
            headers.append((p, meta, idx))

    if not headers:
        return DixonExtractionResult(
            extracted=False,
            files=file_list,
            total_input_files=len(file_list),
        )

    series_uids = {meta.get("0020|000e", "").strip() for _, meta, _ in headers}
    series_uids.discard("")
    if len(series_uids) > 1:
        return DixonExtractionResult(
            extracted=False,
            files=file_list,
            total_input_files=len(file_list),
        )

    token_sets = [_extract_raw_type_tokens(meta) for _, meta, _ in headers]
    series_dixon_ctx = any(_has_dixon_context_text(meta) for _, meta, _ in headers) or _has_complementary_dixon_tokens(
        token_sets
    )

    contrast_counts: dict[str, int] = {}
    water_entries: list[tuple[Path, dict[str, str], int]] = []
    for p, meta, idx in headers:
        contrast = classify_dixon_contrast(meta, dixon_context=series_dixon_ctx)
        contrast_counts[contrast] = contrast_counts.get(contrast, 0) + 1
        if contrast == CONTRAST_WATER:
            water_entries.append((p, meta, idx))

    known_contrasts = {k for k, v in contrast_counts.items() if k in KNOWN_CONTRASTS and v > 0}
    if len(known_contrasts) < 2 or not water_entries:
        return DixonExtractionResult(
            extracted=False,
            files=file_list,
            total_input_files=len(file_list),
            contrast_counts=contrast_counts,
        )

    water_entries.sort(
        key=lambda item: _slice_sort_key(
            item[1].get("0020|0032"),
            item[1].get("0020|0037"),
            item[1].get("0020|1041"),
            item[1].get("0020|0013"),
            item[2],
        )
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    water_files: list[Path] = []
    for out_idx, (src, _, _) in enumerate(water_entries, start=1):
        dst = out_dir / f"water_{out_idx:05d}.dcm"
        shutil.copy2(src, dst)
        water_files.append(dst)

    return DixonExtractionResult(
        extracted=True,
        contrast=CONTRAST_WATER,
        files=water_files,
        total_input_files=len(file_list),
        contrast_counts=contrast_counts,
        output_dir=out_dir,
        is_multiframe=False,
    )


def extract_dixon_water_series(files: Sequence[Path], out_dir: Path) -> DixonExtractionResult:
    """Extract only Water-contrast images from a multi-contrast DIXON series.

    Handles classic multi-file single-series DIXON (copying Water files sorted by slice
    position into ``out_dir``) and Enhanced Multi-Frame MR DICOMs (splitting Water frames
    into individual single-frame MR DICOM files in ``out_dir``).

    Returns ``DixonExtractionResult(extracted=False, files=list(files), ...)`` without
    touching ``out_dir`` when the series is non-DIXON, already single-contrast, spans
    multiple ``SeriesInstanceUID`` values, or contains no Water contrast.
    """
    file_list = [Path(f) for f in files]
    out_dir = Path(out_dir)
    if not file_list:
        return DixonExtractionResult(extracted=False, files=[], total_input_files=0)

    pydicom = _import_pydicom()
    if pydicom is not None:
        return _extract_with_pydicom(file_list, out_dir, pydicom)
    return _extract_with_sitk(file_list, out_dir)
