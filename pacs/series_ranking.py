"""Pure-Python DICOM tag-based T2w-fs series scoring and ranking engine.

No heavy dependencies (zero ``torch``, ``SimpleITK``, ``pydicom``, or ``numpy``
imports) so this module can be imported safely in lightweight CLI, PACS, and UI
contexts.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence, TypeVar

T = TypeVar("T")

_NULL_CONTRAST_VALUES = frozenset({
    "",
    "none",
    "no",
    "n/a",
    "na",
    "nil",
    "-",
    "0",
    "false",
    "null",
})

# Sequence / contrast / fat-sat / plane / anatomy patterns
_T2_RE = re.compile(r"(?<![a-z0-9])s?t2(?!\d|\*|[\s_-]?star)", re.IGNORECASE)
_WRONG_SEQ_RE = re.compile(
    r"(?<![a-z0-9])(?:ce)?s?t1(?!\d)"
    r"|(?<![a-z0-9])t2(?:\*|[\s_-]?star)(?![a-z0-9])"
    r"|(?<![a-z])flair(?![a-z])"
    r"|(?<![a-z0-9])(?:dwi|diff|diffusion|adc|b1000|b800|swi|gre|tof|mra|dce|perf|perfusion|localizer|loc|scout|survey|calib|calibration|b0map|b1map)(?![a-z0-9])",
    re.IGNORECASE,
)

_NEGATED_CONTRAST_RE = re.compile(
    r"(?<![a-z])(?:non|no|without|w/o|pre)[\s_-]*(?:contrast|ce|gd|gado\w*|enhanc\w*)(?![a-z])",
    re.IGNORECASE,
)
_POST_CONTRAST_RE = re.compile(
    r"(?:\+c(?![a-z0-9])|(?<![a-z0-9])c\+|(?<![a-z0-9])(?:ce|cet1|cet2|post|post[\s_-]*c|post[\s_-]*gd|post[\s_-]*contrast|gd|gado|gadolinium|contrast|enhanced|dynamic|dce)(?![a-z0-9]))",
    re.IGNORECASE,
)

_NEGATED_FAT_SAT_RE = re.compile(r"(?<![a-z])(no|non|without|w/o)[\s_-]*(fs|fat)", re.IGNORECASE)
_DIXON_RE = re.compile(r"(?<![a-z])(m?dixon(?:xd)?|ideal|flex)(?![a-z])", re.IGNORECASE)
_DIXON_NON_WATER_RE = re.compile(
    r"(?<![a-z])(?:fat(?![a-z]|[\s_-]?(?:sat|supp))|ip|in[\s_-]?phase|op|opp|opposed|out[\s_-]?(?:of[\s_-]?)?phase)(?![a-z])"
    r"|(?<![a-z0-9])f(?![a-z0-9])",
    re.IGNORECASE,
)
_DIXON_WATER_RE = re.compile(r"(?<![a-z])water(?![a-z])|(?<![a-z0-9])w(?![a-z0-9])", re.IGNORECASE)
_FAT_SAT_RE = re.compile(
    r"(?<![a-z])(fs|fat[\s_-]?sat\w*|fat[\s_-]?supp\w*|spir|spair|stir)(?![a-z])",
    re.IGNORECASE,
)

_AXIAL_RE = re.compile(r"(?<![a-z0-9])(?:tra|ax|axial|trans|transverse)(?![a-z0-9])", re.IGNORECASE)
_CORONAL_RE = re.compile(r"(?<![a-z0-9])(?:cor|coronal)(?![a-z0-9])", re.IGNORECASE)
_SAGITTAL_RE = re.compile(r"(?<![a-z0-9])(?:sag|sagittal)(?![a-z0-9])", re.IGNORECASE)

_REFORMAT_3D_RE = re.compile(r"(?<![a-z0-9])(?:3d|mpr|mip|minip|reformat|volume)(?![a-z0-9])", re.IGNORECASE)
_EXPLICIT_2D_TSE_RE = re.compile(r"(?<![a-z0-9])2d[\s_-]*(?:tse|fse)(?![a-z0-9])", re.IGNORECASE)

_ANAT_NP_RE = re.compile(r"(?<![a-z0-9])(?:np|nasopharynx|npc)(?![a-z0-9])", re.IGNORECASE)
_ANAT_HN_RE = re.compile(
    r"(?<![a-z0-9])(?:head|neck|hn|h&n|brain|skull[\s_-]?base|pharynx)(?![a-z0-9])",
    re.IGNORECASE,
)
_ANAT_UNRELATED_RE = re.compile(
    r"(?<![a-z0-9])(?:spine|c[\s_-]?spine|t[\s_-]?spine|l[\s_-]?spine|chest|thorax|abdomen|pelvis|knee|liver|breast|cardiac|shoulder|ankle|wrist|hip|prostate)(?![a-z0-9])",
    re.IGNORECASE,
)

_BAD_IMAGE_TYPES = frozenset({"ADC", "TRACEW", "LOCALIZER", "SECONDARY"})
_EXPLICIT_NON_WATER_IMAGE_TYPES = frozenset({"FAT", "IP", "IN_PHASE", "OP", "OPP", "OPPOSED", "OUT_PHASE"})


@dataclass
class SeriesRankResult:
    score: float
    raw_score: float
    tier: str
    reasons: list[str] = field(default_factory=list)
    plane: str = "unknown"
    is_post_contrast: bool = False
    is_t2w_fs: bool = False


def _get_tag(tags: Mapping[str, Any], *keys: str) -> Any:
    """Return the first non-None, non-empty tag value matching ``keys`` (case-insensitive fallback)."""
    for key in keys:
        if key in tags:
            val = tags[key]
            if val is not None and val != "":
                return val
    lower_map = {str(k).lower(): v for k, v in tags.items()}
    for key in keys:
        lk = key.lower()
        if lk in lower_map:
            val = lower_map[lk]
            if val is not None and val != "":
                return val
    return None


def _as_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (list, tuple)):
        return " ".join(str(x).strip() for x in val if x is not None and str(x).strip())
    return str(val).strip()


def _as_tokens(val: Any) -> list[str]:
    if val is None:
        return []
    raw_items: Sequence[Any]
    if isinstance(val, (list, tuple)):
        raw_items = val
    else:
        raw_items = [val]
    tokens: list[str] = []
    for item in raw_items:
        if item is None:
            continue
        for tok in re.split(r"[\\,\s]+", str(item).strip()):
            if tok:
                tokens.append(tok.upper())
    return tokens


def _as_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        if not val:
            return None
        val = val[0]
    s = str(val).strip()
    if not s:
        return None
    s = re.split(r"[\\,\s]+", s)[0]
    try:
        out = float(s)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _as_int(val: Any) -> int:
    f = _as_float(val)
    if f is None:
        return 0
    return int(round(f))


def detect_plane_from_iop(iop: Any) -> str:
    """Infer anatomical acquisition plane from DICOM ``ImageOrientationPatient``."""
    if iop is None:
        return "unknown"
    raw_vals: list[Any]
    if isinstance(iop, str):
        parts = [p for p in re.split(r"[\\,\s]+", iop.strip()) if p]
        raw_vals = parts
    elif isinstance(iop, (list, tuple)):
        raw_vals = list(iop)
    else:
        return "unknown"

    if len(raw_vals) != 6:
        return "unknown"
    try:
        vals = [float(v) for v in raw_vals]
    except (TypeError, ValueError):
        return "unknown"
    if not all(math.isfinite(v) for v in vals):
        return "unknown"

    rx, ry, rz, cx, cy, cz = vals
    nx = ry * cz - rz * cy
    ny = rz * cx - rx * cz
    nz = rx * cy - ry * cx
    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    if norm < 1e-6:
        return "unknown"

    ax = abs(nx) / norm
    ay = abs(ny) / norm
    az = abs(nz) / norm
    if az >= 0.85:
        return "axial"
    if ay >= 0.85:
        return "coronal"
    if ax >= 0.85:
        return "sagittal"
    return "oblique"


def _series_num_sort_key(series_number: Any) -> tuple[int, int, str]:
    s = str(series_number or "").strip()
    if not s:
        return (1, 0, "")
    try:
        return (0, int(s), s)
    except ValueError:
        try:
            return (0, int(float(s)), s)
        except ValueError:
            return (1, 0, s)


def rank_series(series_list: Sequence[T]) -> list[T]:
    """Return a new list sorted best-first by score desc, numeric series_number asc, then UID."""
    return sorted(
        series_list,
        key=lambda s: (
            -round(float(getattr(s, "t2w_fs_score", 0.0)), 2),
            _series_num_sort_key(getattr(s, "series_number", "")),
            str(getattr(s, "series_instance_uid", None) or getattr(s, "uid", "") or ""),
        ),
    )


def score_t2w_fs_series(tags: Mapping[str, Any]) -> SeriesRankResult:
    """Score a DICOM series as an axial non-contrast T2w-fs / T2 DIXON-W candidate."""
    desc = _as_str(_get_tag(tags, "SeriesDescription", "series_description", "description", "0008|103e", "0008103E"))
    proto = _as_str(_get_tag(tags, "ProtocolName", "protocol_name", "protocol", "0018|1030", "00181030"))
    modality = _as_str(_get_tag(tags, "Modality", "modality", "0008|0060", "00080060"))
    body_part = _as_str(_get_tag(tags, "BodyPartExamined", "body_part_examined", "body_part", "0018|0015", "00180015"))
    n_inst = _as_int(_get_tag(tags, "NumberOfSeriesRelatedInstances", "num_instances", "n_files", "0020|1209", "00201209"))
    n_frames = _as_int(_get_tag(tags, "NumberOfFrames", "number_of_frames", "0028|0008", "00280008"))
    iop = _get_tag(tags, "ImageOrientationPatient", "image_orientation_patient", "0020|0037", "00200037")
    te = _as_float(_get_tag(tags, "EchoTime", "echo_time", "0018|0081", "00180081"))
    tr = _as_float(_get_tag(tags, "RepetitionTime", "repetition_time", "0018|0080", "00180080"))
    scan_opts = _as_tokens(_get_tag(tags, "ScanOptions", "scan_options", "0018|0022", "00180022"))
    scan_seq = _as_tokens(_get_tag(tags, "ScanningSequence", "scanning_sequence", "0018|0020", "00180020"))
    image_type_tokens = _as_tokens(_get_tag(tags, "ImageType", "image_type", "0008|0008", "00080008"))
    contrast_agent = _as_str(_get_tag(tags, "ContrastBolusAgent", "contrast_bolus_agent", "0018|0010", "00180010"))
    contrast_route = _as_str(_get_tag(tags, "ContrastBolusRoute", "contrast_bolus_route", "0018|1040", "00181040"))
    slice_thickness = _as_float(_get_tag(tags, "SliceThickness", "slice_thickness", "0018|0050", "00180050"))
    is_dixon_water_extracted = bool(tags.get("is_dixon_water_extracted", False))

    text = " ".join(t for t in (desc, proto) if t)
    raw = 0.0
    reasons: list[str] = []
    disqualified = False
    non_mr = False

    # 1. Modality
    mod = modality.strip().upper()
    if mod == "MR":
        raw += 10.0
        reasons.append("MR")
    elif mod:
        raw -= 100.0
        disqualified = True
        non_mr = True
        reasons.append(f"Non-MR ({mod})")

    # 2. Sequence weighting (text)
    has_t2_text = bool(_T2_RE.search(text))
    wrong_seq_match = _WRONG_SEQ_RE.search(text)
    has_wrong_seq = bool(wrong_seq_match)
    if has_t2_text:
        raw += 25.0
        reasons.append("T2w")
    if wrong_seq_match is not None:
        raw -= 50.0
        reasons.append(wrong_seq_match.group(0).upper())

    # 3. Post-contrast
    contrast_text = _NEGATED_CONTRAST_RE.sub(" ", text)
    text_post_contrast = bool(_POST_CONTRAST_RE.search(contrast_text))
    tag_post_contrast = (
        contrast_agent.lower() not in _NULL_CONTRAST_VALUES
        or contrast_route.lower() not in _NULL_CONTRAST_VALUES
    )
    is_post_contrast = text_post_contrast or tag_post_contrast
    if is_post_contrast:
        disqualified = True
        raw -= 80.0
        reasons.append("Post-contrast")

    # 4. Fat suppression / DIXON water
    fs_tier1_kind = "none"
    if _NEGATED_FAT_SAT_RE.search(text):
        raw -= 40.0
        reasons.append("Non-FS")
        fs_tier1_kind = "negated"
    elif is_dixon_water_extracted:
        raw += 34.0
        reasons.append("DIXON-W")
        fs_tier1_kind = "dixon_water"
    elif _DIXON_RE.search(text):
        if _DIXON_NON_WATER_RE.search(text):
            raw -= 45.0
            disqualified = True
            reasons.append("DIXON non-water")
            fs_tier1_kind = "dixon_non_water"
        elif _DIXON_WATER_RE.search(text):
            raw += 34.0
            reasons.append("DIXON-W")
            fs_tier1_kind = "dixon_water"
        elif _FAT_SAT_RE.search(text):
            raw += 31.0
            reasons.append("mDIXON-FS")
            fs_tier1_kind = "dixon_combined"
        else:
            raw += 29.0
            reasons.append("DIXON")
            fs_tier1_kind = "dixon_combined"
    elif _FAT_SAT_RE.search(text):
        raw += 34.0
        reasons.append("FS")
        fs_tier1_kind = "fs"

    # 5. Anatomical plane (IOP takes precedence over text)
    iop_plane = detect_plane_from_iop(iop)
    if iop_plane != "unknown":
        plane = iop_plane
        from_iop = True
    elif _AXIAL_RE.search(text):
        plane = "axial"
        from_iop = False
    elif _CORONAL_RE.search(text):
        plane = "coronal"
        from_iop = False
    elif _SAGITTAL_RE.search(text):
        plane = "sagittal"
        from_iop = False
    else:
        plane = "unknown"
        from_iop = False

    if plane == "axial":
        raw += 20.0
        reasons.append("Axial (IOP)" if from_iop else "Axial")
    elif plane == "coronal":
        raw -= 28.0
        reasons.append("Coronal (IOP)" if from_iop else "Coronal")
    elif plane == "sagittal":
        raw -= 28.0
        reasons.append("Sagittal (IOP)" if from_iop else "Sagittal")
    elif plane == "oblique":
        raw -= 10.0
        reasons.append("Oblique (IOP)")

    if _REFORMAT_3D_RE.search(text) and not _EXPLICIT_2D_TSE_RE.search(text):
        raw -= 15.0
        reasons.append("3D/Reformat")

    # 6. Anatomy
    anat_text = " ".join(t for t in (body_part, desc, proto) if t)
    if _ANAT_NP_RE.search(anat_text):
        raw += 8.0
        reasons.append("NP")
    elif _ANAT_HN_RE.search(anat_text):
        raw += 4.0
        reasons.append("Head/Neck")
    if _ANAT_UNRELATED_RE.search(anat_text):
        raw -= 25.0
        reasons.append("Unrelated anatomy")

    # 7. Instance / slice count
    if n_frames >= 16 or (n_frames >= 8 and n_inst == 1):
        eff_slices = n_frames
    else:
        eff_slices = n_inst

    if eff_slices > 0:
        if eff_slices == 1:
            raw -= 40.0
            reasons.append("1 instance")
        elif 2 <= eff_slices <= 7:
            raw -= 15.0
            reasons.append(f"{eff_slices} slices")
        elif (16 <= eff_slices <= 65) or (fs_tier1_kind == "dixon_combined" and 60 <= eff_slices <= 260):
            raw += 8.0
            reasons.append(f"{eff_slices} slices")
        elif (8 <= eff_slices <= 15) or (66 <= eff_slices <= 120):
            raw += 3.0
            reasons.append(f"{eff_slices} slices")
        elif eff_slices > 120:
            raw -= 5.0
            reasons.append(f"{eff_slices} slices")

    # 8. Tier-2 physics & geometry
    has_t2_physics = False
    if te is not None and tr is not None:
        if te >= 60.0 and tr >= 2000.0:
            has_t2_physics = True
            raw += 20.0 if not has_t2_text else 5.0
            reasons.append("T2 physics")
        elif te <= 25.0 and tr <= 1000.0:
            disqualified = True
            raw -= 35.0
            reasons.append("T1 physics")

    has_scanopt_fs = False
    if scan_opts and fs_tier1_kind != "negated":
        if any(tok in {"FS", "SPIR", "SPAIR"} for tok in scan_opts):
            has_scanopt_fs = True
            if fs_tier1_kind == "none":
                raw += 22.0
                reasons.append("ScanOpt FS")
            elif fs_tier1_kind == "dixon_combined":
                raw += 4.0
                reasons.append("ScanOpt FS")
            elif fs_tier1_kind in ("fs", "dixon_water"):
                raw += 2.0

    if scan_seq:
        if "EP" in scan_seq:
            disqualified = True
            raw -= 35.0
            reasons.append("EPI/DWI")
        elif "SE" in scan_seq:
            raw += 5.0 if not has_t2_text else 2.0

    image_type_water = False
    if image_type_tokens:
        in_dixon_ctx = bool(_DIXON_RE.search(text)) or is_dixon_water_extracted
        bad_hits = [tok for tok in image_type_tokens if tok in _BAD_IMAGE_TYPES]
        if bad_hits:
            disqualified = True
            raw -= 30.0
            reasons.append(f"ImageType {bad_hits[0]}")
        elif not is_dixon_water_extracted and (
            any(tok in _EXPLICIT_NON_WATER_IMAGE_TYPES for tok in image_type_tokens)
            or (in_dixon_ctx and "F" in image_type_tokens)
        ):
            disqualified = True
            raw -= 30.0
            reasons.append("ImageType non-water")
        elif in_dixon_ctx and ("WATER" in image_type_tokens or "W" in image_type_tokens):
            image_type_water = True
            raw += 6.0 if fs_tier1_kind != "dixon_water" else 2.0
            reasons.append("Water")

    if slice_thickness is not None and slice_thickness > 0:
        if 2.5 <= slice_thickness <= 5.5:
            raw += 8.0
            reasons.append(f"{slice_thickness:.1f} mm")
        elif slice_thickness < 1.5 or slice_thickness > 7.0:
            raw -= 10.0
            reasons.append(f"{slice_thickness:.1f} mm")

    has_t2_evidence = has_t2_text or has_t2_physics
    has_fs_evidence = (
        fs_tier1_kind in ("fs", "dixon_water", "dixon_combined")
        or has_scanopt_fs
        or image_type_water
    )
    is_t2w_fs = (
        (not disqualified)
        and (not has_wrong_seq)
        and (fs_tier1_kind not in ("negated", "dixon_non_water"))
        and has_t2_evidence
        and has_fs_evidence
    )

    if non_mr:
        score = 0.0
    else:
        score = round(max(0.0, min(100.0, raw)), 1)
        if not has_fs_evidence and not disqualified and score > 65.0:
            score = 65.0

    if disqualified or score < 40.0:
        tier = "unlikely"
    elif score >= 70.0 and is_t2w_fs:
        tier = "recommended"
    else:
        tier = "possible"

    return SeriesRankResult(
        score=score,
        raw_score=round(raw, 1),
        tier=tier,
        reasons=reasons,
        plane=plane,
        is_post_contrast=is_post_contrast,
        is_t2w_fs=is_t2w_fs,
    )
