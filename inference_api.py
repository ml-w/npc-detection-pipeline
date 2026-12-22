"""Shared inference API for the NPC (rAIdiologist) Gradio / Streamlit front-ends.

One entry point for one case, :func:`run_inference` (used by ``app_gradio.py``), and :func:`run_inference_batch`
for several uploads, each scored as its own case (used by ``app_streamlit.py``).

Pipeline
--------
1. **Input detection** (:func:`detect_input`): NIfTI (``.nii`` / ``.nii.gz``) or DICOM (loose files, folder or
   ``.zip``) is recognised automatically.
2. **Normalisation**: DICOM is *always* converted to NIfTI and normalised; NIfTI is normalised only when
   ``normalize=True`` (unticked = the file is treated as already normalised).
3. **Localisation** (optional, ``localize=True`` by default): tumour segmentation for tumour-centred crop.
   Independent of the NIfTI normalisation checkbox; when skipped, the input is centre-cropped instead.
4. **Model**: rAIdiologist (CNN + Transformer rater) on CUDA / MPS / CPU (auto-selected).
5. **Output**: malignancy probability and, optionally, the Transformer self-attention volume
   (:class:`InferenceResult`).

The network needs ``pytorch_med_imaging``, ``mnts`` (mri-normalization-tools) and the weights described in
``models_weights/instructions-to-obtain-model-weights.md``.  It has NOT been verified here (no weights available).

Output channels
---------------
The docs say the network emits 2 channels; the actual ``rAIdiologist_Transformer.forward_`` stacks **3**:
``out[:, 0]`` = CNN/RNN fused prediction logit, ``out[:, 1]`` = RNN confidence (already sigmoid-scaled to
0.2..0.8), ``out[:, 2]`` = RNN-only prediction logit.  The score reported is ``sigmoid(out[:, 0])`` (the same
quantity ``rAIdiologistInferencer`` writes to ``results.csv``).
"""
from __future__ import annotations

import gzip
import hashlib
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import zipfile
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
if TYPE_CHECKING:
    import SimpleITK as sitk
    import torch
    import torch.nn as nn

from attention_render import axial_view, reduce_attention  # noqa: F401

logger = logging.getLogger("npc_ui")
REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = REPO_ROOT / "models_weights"
DEFAULT_CHECKPOINT = DEFAULT_MODELS_DIR / "rAIdiologist_B01.pt"

PATCH_SIZE = (320, 320, 25)        # H, W, S expected by the network (see rAIdiologist_transform_inf.yaml)
DECISION_THRESHOLD = 0.5
INTERNAL_CASE_ID = "NPC0001"       # matches the pipeline's id globber ``^[a-zA-Z]{0,5}[0-9]+``

ProgressFn = Callable[[float, str], None]


# --------------------------------------------------------------------------------------------------
# Public data types
# --------------------------------------------------------------------------------------------------
class InputError(ValueError):
    """The uploaded data cannot be interpreted (user-facing message)."""


class ModelUnavailableError(RuntimeError):
    """A checkpoint or dependency is missing (user-facing message)."""


@dataclass
class DicomSeries:
    uid: str                             # SeriesInstanceUID
    description: str                     # SeriesDescription (0008,103E)
    modality: str                        # Modality (0008,0060)
    series_number: str                   # SeriesNumber (0020,0011)
    n_files: int
    files: List[Path]                    # in SimpleITK reading order
    is_t2w_fs: bool                      # T2-weighted fat-saturated, see _is_t2w_fs
    t2w_fs_score: float = 0.0
    rank_tier: str = "unlikely"
    rank_reasons: List[str] = field(default_factory=list)
    plane: str = "unknown"
    is_post_contrast: bool = False


@dataclass
class InferenceResult:
    case_id: str
    score: float                         # sigmoid(out[:, 0]) in [0, 1]
    decision: bool                       # score >= DECISION_THRESHOLD
    device: str
    input_kind: str                      # "nifti" | "dicom"
    normalized: bool                     # True if a normalisation step ran in this call
    raw_outputs: List[float]             # raw network outputs [fused logit, rnn confidence, rnn-only logit]
    elapsed_s: float
    input_hash: str                      # content hash of the input: SHA-256 of the NIfTI file, or series hash for DICOM
    dual_crop: bool                      # True if the dual-crop inference path was active
    lr_merge: bool = False               # True if patient L<->R mirror merge (symmetric TTA) was active
    warnings: List[str] = field(default_factory=list)
    volume: Optional[np.ndarray] = None      # (H, W, S) float32, RAS+, first slice dropped (as the attention)
    attention: Optional[np.ndarray] = None   # (layers, H, W, S) int16, 0..1000 (same scaling as results viewer)
    segmentation: Optional[np.ndarray] = None  # (H, W, S) uint8 tumour mask in the same grid as ``volume``; None = not run
    segmentation_image: Optional[sitk.Image] = None  # same mask on the ORIGINAL input grid; see export_segmentation
    dicom_tags: Optional[Dict[str, str]] = None  # Patient metadata from DICOM headers
    normalized_image: Optional[sitk.Image] = None  # The normalized T2w-fs image



    @property
    def label(self) -> str:
        return "Suspicious for NPC" if self.decision else "Not suspicious"

    def summary(self) -> str:
        return (f"{self.case_id}: P(malignant) = {self.score:.3f} -> {self.label} "
                f"[{self.device}, {self.elapsed_s:.1f}s]")


@dataclass
class CaseOutcome:
    name: str                                  # uploaded file name for NIfTI; "DICOM series" for a DICOM upload
    result: Optional[InferenceResult] = None
    error: Optional[str] = None                # user-facing message; exactly one of result / error is set
    input_hash: str = ""                       # == result.input_hash on success; "" when the case failed


# --------------------------------------------------------------------------------------------------
# Environment helpers
# --------------------------------------------------------------------------------------------------

def pick_device(preferred: str = "auto") -> torch.device:
    """CUDA > MPS > CPU unless ``preferred`` names one explicitly."""
    import torch
    preferred = (preferred or "auto").strip().lower()
    if preferred != "auto":
        if preferred == "cuda" or preferred.startswith("cuda:"):
            if not torch.cuda.is_available():
                raise ModelUnavailableError("CUDA was requested but is not available.")
            if preferred.startswith("cuda:"):
                idx_str = preferred.split(":", 1)[1]
                try:
                    idx = int(idx_str)
                except ValueError as exc:
                    raise InputError(f"Invalid CUDA device specifier: '{preferred}'.") from exc
                if idx < 0:
                    raise InputError(f"Invalid CUDA device index: {idx}.")
                device_count = torch.cuda.device_count() if hasattr(torch.cuda, "device_count") else 1
                if idx >= device_count:
                    raise ModelUnavailableError(
                        f"CUDA device '{preferred}' was requested, but only {device_count} device(s) available."
                    )
        elif preferred == "mps" or preferred.startswith("mps:"):
            if not torch.backends.mps.is_available():
                raise ModelUnavailableError("MPS was requested but is not available.")
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------------------------------
# Content hashing (content-addressable cache keys)
# --------------------------------------------------------------------------------------------------
_HASH_CHUNK = 1 << 20
_FILE_HASH_MEMO: Dict[Tuple[str, int, int, int], str] = {}
_FILE_HASH_MAX = 1000
_FILE_HASH_LOCK = threading.Lock()


def get_file_hash(path: Path) -> str:
    """SHA-256 hex digest of ``path``'s content, memoised per process on ``(path, size, mtime_ns, inode)``."""
    path = Path(path)
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns, st.st_ino)
    with _FILE_HASH_LOCK:
        cached = _FILE_HASH_MEMO.get(key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_HASH_CHUNK):
            h.update(chunk)
    digest = h.hexdigest()
    with _FILE_HASH_LOCK:
        if len(_FILE_HASH_MEMO) >= _FILE_HASH_MAX:
            _FILE_HASH_MEMO.clear()                    # simple flush when full
        _FILE_HASH_MEMO[key] = digest
    return digest


def get_series_hash(files: List[Path]) -> str:
    """SHA-256 hex digest of the sorted per-file content hashes of a DICOM series (independent of file names/order)."""
    h = hashlib.sha256()
    for digest in sorted(get_file_hash(f) for f in files):
        h.update(digest.encode("ascii"))
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------
# Temp directory cleanup
# --------------------------------------------------------------------------------------------------
TEMP_DIR_PREFIXES = (
    "npc_up_", "npc_scan_", "npc_seg_", "npc_ui_", "npc_batch_", "npc_report_", "npc_segzip_",
    "npc_pacs_pull_",
)
_PID_MARKER = ".npc_pid"
MAX_ZIP_FILES = 5000
MAX_ZIP_BYTES = 4 * 1024 ** 3


def _mkdtemp(prefix: str) -> Path:
    """Create a temp directory stamped with the current PID so concurrent cleanup skips active owners."""
    d = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        (d / _PID_MARKER).write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass
    return d


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def clear_all_caches() -> None:
    """Clear all in-process memory caches and the persistent disk cache."""
    # 1. Clear memory caches
    with _FILE_HASH_LOCK:
        _FILE_HASH_MEMO.clear()
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()
    with _INFERENCE_CACHE_LOCK:
        _INFERENCE_CACHE.clear()

    # 2. Clear disk cache
    with _PREPROCESS_CACHE_LOCK:
        if PREPROCESS_CACHE_DIR.exists():
            shutil.rmtree(PREPROCESS_CACHE_DIR, ignore_errors=True)
            PREPROCESS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 3. Request Streamlit to clear its own caches (handled in UI layer)
    logger.info("All caches cleared.")


def cleanup_temp_dirs(min_age_seconds: float = 0.0, respect_active_pids: bool = True) -> int:
    """Remove stale ``npc_*`` directories in the system temp dir.

    Returns the number of directories removed.  Entries that cannot be removed, are owned by a live PID
    (when ``respect_active_pids=True``), or are younger than ``min_age_seconds`` are skipped.
    """
    root = Path(tempfile.gettempdir())
    now = time.time()
    removed = 0
    for prefix in TEMP_DIR_PREFIXES:
        for d in root.glob(prefix + "*"):
            if not d.is_dir() or d.is_symlink():
                continue
            if min_age_seconds > 0.0:
                try:
                    if (now - d.stat().st_mtime) < min_age_seconds:
                        continue
                except OSError:
                    continue
            if respect_active_pids:
                pid_file = d / _PID_MARKER
                if pid_file.is_file():
                    try:
                        owner_pid = int(pid_file.read_text(encoding="utf-8").strip())
                    except (OSError, ValueError):
                        owner_pid = -1
                    if _is_pid_alive(owner_pid):
                        continue
            shutil.rmtree(d, ignore_errors=True)
            removed += not d.exists()
    return removed

# --------------------------------------------------------------------------------------------------
# Input detection
# --------------------------------------------------------------------------------------------------
def _is_nifti(p: Path) -> bool:
    n = p.name.lower()
    return n.endswith(".nii") or n.endswith(".nii.gz")


def _is_dicom_file(p: Path) -> bool:
    """True for ``.dcm`` / ``.ima`` files (trusted by extension: anonymised files may lack the preamble) and for any
    other non-NIfTI / non-Zip file carrying the ``DICM`` magic at offset 128 (PACS exports often use UID-based names)."""
    if _is_nifti(p) or p.suffix.lower() == ".zip":
        return False
    if p.suffix.lower() in {".dcm", ".ima"}:
        return True
    try:
        with open(p, "rb") as fh:
            fh.seek(128)
            return fh.read(4) == b"DICM"
    except OSError:
        return False


def _max_zip_bytes() -> int:
    raw = os.environ.get("NPC_MAX_ZIP_BYTES")
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return MAX_ZIP_BYTES


def _is_ignored_archive_member(rel_path: str) -> bool:
    parts = [seg for seg in rel_path.replace("\\", "/").split("/") if seg]
    return any(seg == "__MACOSX" or (seg.startswith(".") and seg not in (".", "..")) for seg in parts)


def _safe_extract(zip_path: Path, dest: Path) -> List[Path]:
    out: List[Path] = []
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    max_bytes = _max_zip_bytes()
    total_bytes = 0
    file_count = 0
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                target = (dest / info.filename).resolve()
                if dest_resolved not in target.parents:       # zip-slip guard (always runs before skip)
                    raise InputError(f"Unsafe path in zip archive: {info.filename}")
                if _is_ignored_archive_member(info.filename):
                    continue
                file_count += 1
                if file_count > MAX_ZIP_FILES:
                    raise InputError(
                        f"Zip archive '{zip_path.name}' exceeds maximum file limit ({MAX_ZIP_FILES})."
                    )
                if info.file_size > max_bytes - total_bytes:
                    raise InputError(
                        f"Zip archive '{zip_path.name}' exceeds maximum uncompressed size ({max_bytes} bytes)."
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as dst:
                    while True:
                        chunk = src.read(65536)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > max_bytes:
                            dst.close()
                            target.unlink(missing_ok=True)
                            raise InputError(
                                f"Zip archive '{zip_path.name}' exceeds maximum uncompressed size ({max_bytes} bytes)."
                            )
                        dst.write(chunk)
                out.append(target)
    except InputError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, RuntimeError, zlib.error) as exc:
        raise InputError(f"Cannot read zip archive '{zip_path.name}': {exc}") from exc
    return out


def _expand(paths: Iterable[Union[str, Path]], scratch: Path) -> List[Path]:
    files: List[Path] = []
    zip_idx = 0
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise InputError(f"File not found: {p}")
        if p.is_dir():
            for q in sorted(p.rglob("*")):
                if not q.is_file():
                    continue
                rel_parts = q.relative_to(p).parts
                if any(part == "__MACOSX" or part.startswith(".") for part in rel_parts):
                    continue
                files.append(q)
        elif p.suffix.lower() == ".zip":
            files.extend(_safe_extract(p, scratch / f"zip_{zip_idx}"))
            zip_idx += 1
        else:
            files.append(p)
    return files


def _validate_nifti(path: Path) -> None:
    """Fail early, with a user-facing message, on empty / corrupt / non-3D / multi-component NIfTI files."""
    import SimpleITK as sitk
    if path.stat().st_size == 0:
        raise InputError(f"'{path.name}' is an empty (0-byte) file.")
    try:
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(path))
        reader.ReadImageInformation()
        dim, size = reader.GetDimension(), reader.GetSize()
        n_comp = reader.GetNumberOfComponents()
    except RuntimeError as exc:
        logger.debug("NIfTI header read failed: %s", exc)
        raise InputError(f"'{path.name}' is corrupt or not a readable NIfTI image.") from exc
    if dim != 3 or any(s < 2 for s in size):
        raise InputError(f"'{path.name}' is not a 3D volume (dimension={dim}, size={tuple(size)}).")
    if n_comp != 1:
        raise InputError(
            f"'{path.name}' must be a scalar volume (1 component per voxel, got {n_comp})."
        )


def detect_input(paths: Sequence[Union[str, Path]], scratch: Path) -> Tuple[str, List[Path]]:
    """Return ``(kind, files)``: ``"nifti"`` with every NIfTI file (one case each) or ``"dicom"`` with a series' files.

    Raises :class:`InputError` for empty / mixed / unsupported uploads. NIfTI files are NOT validated here (see
    :func:`_score_case`).
    """
    files = _expand(paths, scratch)
    if not files:
        raise InputError("No file was provided.")
    niftis = [f for f in files if _is_nifti(f)]
    dicoms = [f for f in files if not _is_nifti(f) and _is_dicom_file(f)]
    if niftis and dicoms:
        raise InputError("Mixed NIfTI and DICOM upload; provide one or the other.")
    if niftis:
        return "nifti", niftis
    if dicoms:
        return "dicom", dicoms
    raise InputError("Unsupported input. Provide one or more .nii/.nii.gz files or a DICOM series "
                     "(files, folder or .zip).")


def detect_input_summary(paths: List[Path], series: Optional[List[DicomSeries]] = None) -> dict:
    """Count the uploaded files by kind: ``{"nifti", "dicom", "zip", "other", "series"}``.

    ``paths`` are the files as given (no archive expansion).  ``series`` is the number of DICOM series, obtained
    from :func:`list_dicom_series` when DICOM files (or zip archives that may contain them) are present; pass an
    already-computed ``series`` list to avoid scanning twice.  Unreadable / DICOM-less inputs count 0 series.
    """
    counts = {"nifti": 0, "dicom": 0, "zip": 0, "other": 0, "series": 0}
    for raw in paths:
        p = Path(raw)
        if _is_nifti(p):
            counts["nifti"] += 1
        elif p.suffix.lower() == ".zip":
            counts["zip"] += 1
        elif _is_dicom_file(p):
            counts["dicom"] += 1
        else:
            counts["other"] += 1
    if series is None and (counts["dicom"] or counts["zip"]):
        with tempfile.TemporaryDirectory(prefix="npc_scan_") as scratch:
            try:
                series = list_dicom_series(paths, Path(scratch))
            except InputError:
                series = []
    counts["series"] = len(series or [])
    return counts


# --------------------------------------------------------------------------------------------------
# DICOM conversion
# --------------------------------------------------------------------------------------------------
def _stage_dicom(files: Sequence[Path], dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(files):
        shutil.copy2(f, dest / f"{i:05d}.dcm")
    return dest


_T2_RE = re.compile(r"(?<![a-z0-9])s?t2(?!\d)", re.IGNORECASE)
_FAT_SAT_RE = re.compile(r"(?<![a-z])(fs|fat[\s_-]?sat\w*|fat[\s_-]?supp\w*|spir|spair)(?![a-z])", re.IGNORECASE)
_NEGATED_FAT_SAT_RE = re.compile(r"(?<![a-z])(no|non|without|w/o)[\s_-]*(fs|fat)", re.IGNORECASE)
_DIXON_RE = re.compile(r"(?<![a-z])(m?dixon(?:xd)?|ideal|flex)(?![a-z])", re.IGNORECASE)
_DIXON_NON_WATER_RE = re.compile(
    r"(?<![a-z])(?:fat(?![a-z]|[\s_-]?(?:sat|supp))|ip|in[\s_-]?phase|op|opp|opposed|out[\s_-]?(?:of[\s_-]?)?phase)(?![a-z])"
    r"|(?<![a-z0-9])f(?![a-z0-9])",
    re.IGNORECASE,
)


def _is_t2w_fs(*texts: str) -> bool:
    """True when the texts (SeriesDescription, ProtocolName) name a T2-weighted fat-saturated or DIXON water sequence.

    T2: a ``T2`` / ``sT2`` token (``T2_TSE``, ``T2W``, ``ax_t2``, ``sT2_FS_mDIXON_TRA``); ``T2FLAIR`` also matches T2
    but is not fat-sat, so it is not flagged.  Fat-sat: ``FS``, ``fat sat`` / ``fat-saturated``, ``SPIR`` / ``SPAIR``,
    ``fat suppressed``.  DIXON water / multi-contrast DIXON: ``DIXON``, ``mDIXON``, ``IDEAL``, ``FLEX`` (excluding
    explicitly non-water reconstructions such as Fat / ``F``, In-Phase / ``IP``, Out-of-Phase / ``OP`` / ``OPP`` /
    ``OPPOSED``).  Negated forms (``non-FS``, ``no fat sat``, ``without fat sat``) are rejected.  Case-insensitive.
    """
    text = " ".join(t for t in texts if t)
    if not _T2_RE.search(text) or _NEGATED_FAT_SAT_RE.search(text):
        return False
    if _DIXON_RE.search(text):
        return not bool(_DIXON_NON_WATER_RE.search(text))
    return bool(_FAT_SAT_RE.search(text))


def _read_dicom_series(files: Sequence[Path]) -> "sitk.Image":
    """Read one series (files in GDCM order, as returned by :func:`list_dicom_series`) as a 3D SimpleITK image."""
    import SimpleITK as sitk
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([str(f) for f in files])
    try:
        image = reader.Execute()
    except RuntimeError as exc:
        raise InputError(f"DICOM series cannot be read (corrupt or truncated files): "
                         f"{str(exc).strip().splitlines()[0][:160]}") from exc
    if image.GetDimension() != 3 or image.GetSize()[2] < 2:
        raise InputError("The DICOM series is not a 3D volume.")
    return image


def _dicom_tags(path: Path) -> Dict[str, str]:
    """Extract patient and study metadata from a DICOM file header."""
    import SimpleITK as sitk
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.LoadPrivateTagsOn()
    reader.ReadImageInformation()

    def get(key: str) -> str:
        return reader.GetMetaData(key).strip() if reader.HasMetaDataKey(key) else ""

    return {
        "description": get("0008|103e"),
        "protocol": get("0018|1030"),
        "modality": get("0008|0060"),
        "BodyPartExamined": get("0018|0015"),
        "series_number": get("0020|0011"),
        "PatientName": get("0010|0010"),
        "PatientID": get("0010|0020"),
        "PatientSex": get("0010|0040"),
        "PatientAge": get("0010|1010"),
        "StudyDate": get("0008|0020"),
        "StationName": get("0008|1010"),
        # Tier-2 physics / geometry tags for series ranking
        "ImageOrientationPatient": get("0020|0037"),
        "EchoTime": get("0018|0081"),
        "RepetitionTime": get("0018|0080"),
        "ScanOptions": get("0018|0022"),
        "ScanningSequence": get("0018|0020"),
        "SequenceVariant": get("0018|0021"),
        "ImageType": get("0008|0008"),
        "ContrastBolusAgent": get("0018|0010"),
        "ContrastBolusRoute": get("0018|1040"),
        "SliceThickness": get("0018|0050"),
        "PixelSpacing": get("0028|0030"),
        "NumberOfFrames": get("0028|0008"),
    }


def list_dicom_series(paths: Sequence[Union[str, Path]], scratch: Path) -> List[DicomSeries]:
    """Group the DICOM files in ``paths`` (files, folder or zip) into series with SimpleITK / GDCM.

    Each :class:`DicomSeries` lists its files in the order SimpleITK reads them and carries ``is_t2w_fs``.
    Raises :class:`InputError` when there are no DICOM files.
    """
    import SimpleITK as sitk
    files = [f for f in _expand(paths, scratch / "expand") if _is_dicom_file(f)]
    if not files:
        raise InputError("No DICOM files found.")
    # GDCM's series functions take a directory: stage numbered copies, then map each back to its original file.
    staged = _stage_dicom(files, scratch / "series_scan")
    series: List[DicomSeries] = []
    try:
        uids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(staged))
    except (RuntimeError, OSError) as exc:
        raise InputError(f"No readable DICOM series found: {exc}") from exc
    try:
        from pacs.dixon import extract_dixon_water_series
    except ImportError:
        extract_dixon_water_series = None
    try:
        from pacs.series_ranking import rank_series, score_t2w_fs_series
    except ImportError:
        rank_series = None
        score_t2w_fs_series = None

    for idx, uid in enumerate(uids):
        try:
            names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(staged), uid)
            if not names:
                continue
            tags = _dicom_tags(Path(names[0]))
        except (RuntimeError, OSError) as exc:
            logger.warning("Skipping unreadable DICOM series %s: %s", uid, exc)
            continue
        series_files = [files[int(Path(n).stem)] for n in names]
        dixon_water_extracted = False
        if extract_dixon_water_series is not None:
            try:
                dixon_res = extract_dixon_water_series(series_files, scratch / f"dixon_water_{idx}")
                if dixon_res.extracted and dixon_res.files:
                    series_files = list(dixon_res.files)
                    dixon_water_extracted = True
                    # Re-read tags from an extracted water slice so ImageType reflects water, not Fat/IP/OP.
                    try:
                        tags = _dicom_tags(series_files[0])
                    except (RuntimeError, OSError):
                        pass
            except Exception as exc:
                logger.debug("DIXON water extraction skipped for series %s: %s", uid, exc)
        if score_t2w_fs_series is not None:
            rank_tags = dict(tags)
            rank_tags["n_files"] = len(series_files)
            rank_tags["is_dixon_water_extracted"] = dixon_water_extracted
            rank_res = score_t2w_fs_series(rank_tags)
            is_t2w_fs = rank_res.is_t2w_fs
            t2w_fs_score = rank_res.score
            rank_tier = rank_res.tier
            rank_reasons = list(rank_res.reasons)
            plane = rank_res.plane
            is_post_contrast = rank_res.is_post_contrast
        else:
            is_t2w_fs = _is_t2w_fs(tags.get("description", ""), tags.get("protocol", ""))
            if dixon_water_extracted:
                desc_text = " ".join(t for t in (tags.get("description", ""), tags.get("protocol", "")) if t)
                if _T2_RE.search(desc_text) and not _NEGATED_FAT_SAT_RE.search(desc_text):
                    is_t2w_fs = True
            t2w_fs_score = 0.0
            rank_tier = "unlikely"
            rank_reasons = []
            plane = "unknown"
            is_post_contrast = False
        series.append(DicomSeries(
            uid=uid,
            description=tags.get("description", ""),
            modality=tags.get("modality", ""),
            series_number=tags.get("series_number", ""),
            n_files=len(series_files),
            files=series_files,
            is_t2w_fs=is_t2w_fs,
            t2w_fs_score=t2w_fs_score,
            rank_tier=rank_tier,
            rank_reasons=rank_reasons,
            plane=plane,
            is_post_contrast=is_post_contrast,
        ))
    if not series:
        raise InputError("No readable DICOM series found.")
    if rank_series is not None:
        return rank_series(series)
    def _num_key(sn: str) -> Tuple[int, int, str]:
        s = str(sn or "").strip()
        try:
            return (0, int(s), s)
        except ValueError:
            return (1, 0, s)
    return sorted(series, key=lambda sr: (_num_key(sr.series_number), sr.uid))


def _select_series(series: List[DicomSeries], series_uid: Optional[str]) -> DicomSeries:
    """The series named by ``series_uid``; with no uid, the only series (ambiguous uploads raise)."""
    if not series:
        raise InputError("No readable DICOM series found.")
    if series_uid is None:
        if len(series) == 1:
            return series[0]
        options = "; ".join(f"{s.description or 'no description'} (series {s.series_number or '?'}, "
                            f"{s.n_files} files, uid {s.uid})" for s in series)
        raise InputError(f"The upload contains {len(series)} DICOM series; choose one: {options}.")
    for s in series:
        if s.uid == series_uid:
            return s
    raise InputError(f"DICOM series {series_uid} is not part of the upload.")


def _attention_volume(playback: torch.Tensor, in_tensor: torch.Tensor, grid: dict) -> np.ndarray:
    """Playback -> ``(layers, H, W, S)`` int16, using the repo's own ``sa_from_playback``."""
    try:
        _ensure_repo_paths()
        from rAIdiologist.config.network.lstm_rater import TransformerEncoderLayerWithAttn
    except Exception as exc:
        raise ModelUnavailableError(
            f"Attention output needs pytorch_med_imaging (see ui/requirements-real.txt): {exc}") from exc
    pb_pred, _ = TransformerEncoderLayerWithAttn.sa_from_playback(playback, in_tensor, grid)
    return pb_pred.data.cpu().numpy()


def _shifted_attention_volume(
    playbacks_and_shifts: Sequence[Tuple[torch.Tensor, Tuple[int, int]]],
    in_tensor: torch.Tensor,
    grid: dict,
    *,
    cnn_stride: int = 32,
) -> np.ndarray:
    """Fused shifted playbacks -> ``(layers, H, W, S)`` int16 via exact-RF coordinate resampling."""
    try:
        _ensure_repo_paths()
        from rAIdiologist.config.network.lstm_rater import TransformerEncoderLayerWithAttn
    except Exception as exc:
        raise ModelUnavailableError(
            f"Attention output needs pytorch_med_imaging (see ui/requirements-real.txt): {exc}") from exc
    pb_pred, _ = TransformerEncoderLayerWithAttn.sa_from_shifted_playbacks(
        playbacks_and_shifts, in_tensor, grid, cnn_stride=cnn_stride
    )
    return pb_pred.data.cpu().numpy()


# --------------------------------------------------------------------------------------------------
# Model loading (cached)
# --------------------------------------------------------------------------------------------------
def _ensure_repo_paths() -> None:
    import sys
    for p in (REPO_ROOT / "discrimination_module", REPO_ROOT / "localisation_module", REPO_ROOT):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


_MODEL_CACHE: dict = {}
_MODEL_MAX = 8                                  # enough for device x dual_crop x checkpoint combinations
_MODEL_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()          # one inference at a time: protects the stateful playback buffers


def load_model(device: torch.device, checkpoint: Optional[Union[str, Path]] = None,
               rai_dual_crop_inference: bool = False) -> nn.Module:
    ckpt = Path(checkpoint or DEFAULT_CHECKPOINT).resolve()
    if not ckpt.is_file():                                           # raise the usual error before hashing
        return _load_real_model(ckpt, rai_dual_crop_inference)
    # Approach 1a uses the exact same single-view 8x8 model for both single-crop and shifted dual-crop,
    # avoiding a duplicate ~2.3 GB GPU model copy when toggling dual-crop.
    key = (str(device), get_file_hash(ckpt))
    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        net = _load_real_model(ckpt, rai_dual_crop_inference=False)
        net = net.to(device).eval()
        if len(_MODEL_CACHE) >= _MODEL_MAX:
            _MODEL_CACHE.clear()                # flush models to free VRAM/RAM
        _MODEL_CACHE[key] = net
        return net


def _load_real_model(checkpoint: Path, rai_dual_crop_inference: bool = False) -> nn.Module:
    import torch
    try:
        _ensure_repo_paths()
        from rAIdiologist.config.network.rAIdiologist import create_rAIdiologist_v5_1
    except Exception as exc:
        raise ModelUnavailableError(
            f"Real mode needs pytorch_med_imaging (see ui/requirements-real.txt): {exc}") from exc
    net = create_rAIdiologist_v5_1(rai_dual_crop_inference=False)
    # A fresh net is in mode 0, where load_state_dict() forwards to ``net.cnn`` only; the checkpoint's keys are
    # prefixed ``cnn.``/``rnn.``, so nothing would load (and strict=False hides it). Leave mode 0 first; the
    # checkpoint then restores its own ``_mode`` buffer.
    net.set_mode(3)
    try:
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(str(checkpoint), map_location="cpu")
    except Exception as exc:
        if isinstance(exc, OSError):
            raise
        logger.warning(
            "torch.load(weights_only=True) failed for %s (%s); retrying with weights_only=False.",
            checkpoint, exc,
        )
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    result = net.load_state_dict(state, strict=False)              # same strictness as PMI's inferencer
    logger.info("Loaded %s: %s", checkpoint, result)
    net.set_mode(-1)                                               # open the inference gate after weights are restored
    if result.missing_keys:
        raise ModelUnavailableError(
            f"Checkpoint {checkpoint} does not match the network: {len(result.missing_keys)} missing keys "
            f"(first: {result.missing_keys[0]}).")
    net.requires_grad_(False)
    net._dual_crop_mode = "shifted_16px" if rai_dual_crop_inference else "off"
    return net


# --------------------------------------------------------------------------------------------------
# Pre-processing and forward
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NetworkGrid:
    """Geometry of the network-input grid, SimpleITK (LPS) convention.

    Records the net effect of ``ToCanonical -> Resample('input') -> CropOrPad(PATCH_SIZE)``; that is all that is
    needed to map a mask on the network grid back to physical space.
    """
    size: Tuple[int, int, int]
    spacing: Tuple[float, float, float]
    origin: Tuple[float, float, float]
    direction: Tuple[float, ...]                # row-major 3x3, as SimpleITK expects


def _network_grid(img) -> NetworkGrid:
    """Read the grid geometry from a transformed torchio image (its affine maps RAS+ voxels to world)."""
    affine = np.asarray(img.affine, dtype=np.float64)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    direction_ras = affine[:3, :3] / spacing
    ras_to_lps = np.diag([-1.0, -1.0, 1.0])
    return NetworkGrid(
        size=tuple(int(v) for v in img.spatial_shape),
        spacing=tuple(float(v) for v in spacing),
        origin=tuple(float(v) for v in ras_to_lps @ affine[:3, 3]),
        direction=tuple(float(v) for v in (ras_to_lps @ direction_ras).ravel()),
    )


def inverse_map_segmentation(mask: np.ndarray, grid: NetworkGrid, reference: "sitk.Image") -> "sitk.Image":
    """Back-project a tumour mask from the network grid onto the original input grid.

    ``mask`` is ``(H, W, S)`` indexed like the network tensor (``grid.size``).  It is placed in physical space by
    ``grid`` and resampled with nearest-neighbour onto ``reference`` (the input image as read by SimpleITK), so the
    result has exactly the reference's size, spacing, origin and direction.  Voxels outside the network crop are 0.
    Needs no model run: any mask on the network grid plus its :class:`NetworkGrid` can be passed.
    """
    import SimpleITK as sitk
    if tuple(mask.shape) != grid.size:
        raise ValueError(f"Mask shape {tuple(mask.shape)} does not match the network grid {grid.size}.")
    seg = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(np.asarray(mask, dtype=np.uint8), (2, 1, 0))))
    seg.SetSpacing(grid.spacing)
    seg.SetOrigin(grid.origin)
    seg.SetDirection(grid.direction)
    return sitk.Resample(seg, reference, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkNearestNeighbor, 0,
                         sitk.sitkUInt8)


def resample_segmentation_to_reference(seg_path: Path, reference: "sitk.Image") -> "sitk.Image":
    """Resample the full uncropped segmentation volume at ``seg_path`` onto ``reference`` (nearest-neighbour)."""
    import SimpleITK as sitk
    seg_img = sitk.Cast(sitk.ReadImage(str(seg_path)) > 0, sitk.sitkUInt8)
    return sitk.Resample(
        seg_img,
        reference,
        sitk.Transform(3, sitk.sitkIdentity),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )


def _prepare_tensor(nii_path: Path, seg_path: Optional[Path]):
    """Replicates rAIdiologist_transform_inf.yaml: ToCanonical -> Resample('input') -> CropOrPad(320,320,25).

    Returns ``(tensor, seg, grid)``: the network input ``(1, 1, 320, 320, 25)``; the same transform applied to the
    segmentation when one was given (``(320, 320, 25)`` uint8, voxel-aligned with the tensor, else None); and the
    :class:`NetworkGrid` the tensor lives on, needed to map a mask back to the input space.
    """
    import torchio as tio
    images = {"input": tio.ScalarImage(str(nii_path))}
    if seg_path is not None:
        images["probmap"] = tio.LabelMap(str(seg_path))
    subject = tio.Subject(**images)
    transform = tio.Compose([
        tio.ToCanonical(),
        tio.Resample("input"),
        tio.CropOrPad(PATCH_SIZE, padding_mode=0, mask_name="probmap" if seg_path is not None else None),
    ])
    try:
        subject = transform(subject)
    except (RuntimeError, OSError, ValueError) as exc:
        raise InputError(f"Cannot read / resample the image (file may be corrupt or truncated): "
                         f"{str(exc).strip().splitlines()[0][:160]}") from exc
    seg = None
    if seg_path is not None:
        seg = (subject["probmap"].data[0] > 0).numpy().astype(np.uint8)
    return subject["input"].data.float().unsqueeze(0), seg, _network_grid(subject["input"])      # (1, 1, 320, 320, 25)


_DUAL_CROP_CNN_STRIDE = 32
_DUAL_CROP_SHIFTS: Tuple[Tuple[int, int], ...] = ((-16, -16), (16, 16))


def _merge_lr_attention(attn_ori: np.ndarray, attn_mir: np.ndarray) -> np.ndarray:
    """Flip mirrored ``(L, H, W, S)`` attention back along patient L<->R axis ``H`` (axis=1),
    average 50/50 with ``attn_ori``, and rescale to ``int16`` in ``[0, 1000]``."""
    ori = np.asarray(attn_ori, dtype=np.float32)
    mir_aligned = np.asarray(attn_mir, dtype=np.float32)[:, ::-1, :, :]
    merged = 0.5 * (ori + mir_aligned)
    max_val = float(merged.max()) if merged.size > 0 else 0.0
    if max_val > 0.0:
        merged = np.rint(merged / max_val * 1000.0)
    else:
        merged = np.zeros_like(merged, dtype=np.float32)
    return np.clip(merged, 0.0, 1000.0).astype(np.int16)


def _forward_single_orientation(net: nn.Module, tensor: torch.Tensor, with_attention: bool):
    import torch
    if getattr(net, "_dual_crop_mode", "off") == "shifted_16px":
        # Approach 1a: exact validated unshifted (0, 0) pass for malignancy score +
        # two independent in-distribution +-16 px replicate-padded passes for Exact-RF attention.
        net.RECORD_ON = False
        net.clean_playback()
        with torch.no_grad():
            out = net(tensor)
        attention = None
        if with_attention:
            _ensure_repo_paths()
            from rAIdiologist.config.network.lstm_rater import TransformerEncoderLayerWithAttn

            playbacks_and_shifts = []
            for dy, dx in _DUAL_CROP_SHIFTS:
                shifted = TransformerEncoderLayerWithAttn.shift_inplane_replicate(tensor, dy, dx)
                net.RECORD_ON = True
                net.clean_playback()
                with torch.no_grad():
                    _ = net(shifted)
                playback = net.get_playback()
                if not playback:
                    raise RuntimeError("Network produced no attention playback during shifted dual-crop pass.")
                playbacks_and_shifts.append((playback[-1], (dy, dx)))
                net.clean_playback()
            grid = {"h": net._grid_size[0], "w": net._grid_size[1], "s": tensor.shape[-1] - 1, "views": 1}
            attention = _shifted_attention_volume(
                playbacks_and_shifts, tensor, grid, cnn_stride=_DUAL_CROP_CNN_STRIDE
            )
        net.RECORD_ON = False
        net.clean_playback()
        return out, attention

    net.RECORD_ON = with_attention
    net.clean_playback()
    with torch.no_grad():
        out = net(tensor)
    attention = None
    if with_attention:
        playback = net.get_playback()
        if not playback:
            raise RuntimeError("Network produced no attention playback.")
        grid = {"h": net._grid_size[0], "w": net._grid_size[1], "s": tensor.shape[-1] - 1,
                "views": 2 if getattr(net, '_dual_view_inference_enabled', lambda: False)() else 1}
        attention = _attention_volume(playback[-1], tensor, grid)
    net.clean_playback()
    return out, attention


def _forward(net: nn.Module, tensor: torch.Tensor, with_attention: bool, *, lr_merge: bool = False):
    import torch
    out_ori, attn_ori = _forward_single_orientation(net, tensor, with_attention)
    if not lr_merge:
        return out_ori, attn_ori
    # Patient L<->R mirror orientation in canonical RAS+ (dim 2 = H)
    mir_tensor = torch.flip(tensor, dims=[2])
    out_mir, attn_mir = _forward_single_orientation(net, mir_tensor, with_attention)
    out = 0.5 * (out_ori + out_mir)
    attention = (
        _merge_lr_attention(attn_ori, attn_mir)
        if (with_attention and attn_ori is not None and attn_mir is not None)
        else None
    )
    return out, attention


def _parse_scores(out: torch.Tensor) -> Tuple[float, List[float]]:
    import torch
    out = out.detach().float().cpu().reshape(-1)
    if out.numel() < 1:
        raise RuntimeError("Empty network output.")
    return float(torch.sigmoid(out[0])), [float(v) for v in out]


# --------------------------------------------------------------------------------------------------
# Preprocessing (normalisation / localisation via the repo's own CLI functions)
# --------------------------------------------------------------------------------------------------
PREPROCESS_CACHE_VERSION = "1"
PREPROCESS_CACHE_DIR = Path.home() / ".cache" / "npc-pipeline" / "preprocess"
_PREPROCESS_CACHE_LOCK = threading.Lock()


def _get_preprocess_cache(cache_key: str) -> Optional[Tuple[Path, Optional[Path], bool, List[str]]]:
    """Return ``(nii, seg_or_None, ran_norm, warnings)`` from the disk cache, or ``None`` on a miss."""
    import json
    entry = PREPROCESS_CACHE_DIR / cache_key
    with _PREPROCESS_CACHE_LOCK:
        try:
            meta = json.loads((entry / "meta.json").read_text(encoding="utf-8"))
            nii = entry / meta["nii"]
            seg = entry / meta["seg"] if meta.get("seg") else None
            if not nii.is_file() or (seg is not None and not seg.is_file()):
                return None
            return nii, seg, bool(meta["ran_norm"]), list(meta.get("warnings", []))
        except (OSError, ValueError, KeyError):
            return None


def _set_preprocess_cache(cache_key: str, nii: Path, seg: Optional[Path], ran_norm: bool,
                          warnings: List[str]) -> None:
    """Persist preprocessing results atomically (temp dir then rename); failures are logged, never raised."""
    import json
    entry = PREPROCESS_CACHE_DIR / cache_key
    with _PREPROCESS_CACHE_LOCK:
        if entry.exists():
            return
        tmp = None
        try:
            PREPROCESS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = Path(tempfile.mkdtemp(prefix=f".{cache_key[:12]}_", dir=PREPROCESS_CACHE_DIR))
            nii_name = "normalized" + (".nii.gz" if Path(nii).name.lower().endswith(".nii.gz") else ".nii")
            shutil.copy2(nii, tmp / nii_name)
            seg_name = None
            if seg is not None:
                seg_name = "segmentation" + (".nii.gz" if Path(seg).name.lower().endswith(".nii.gz") else ".nii")
                shutil.copy2(seg, tmp / seg_name)
            (tmp / "meta.json").write_text(json.dumps(
                {"nii": nii_name, "seg": seg_name, "ran_norm": bool(ran_norm), "warnings": list(warnings)}),
                encoding="utf-8")
            tmp.rename(entry)
        except OSError as exc:
            logging.getLogger(__name__).warning("Preprocess cache write failed: %s", exc)
            if tmp is not None:
                shutil.rmtree(tmp, ignore_errors=True)


def _dir_weights_hash(path: Path) -> str:
    """SHA-256 over the relative names and contents of every file under ``path`` ('' if missing)."""
    path = Path(path)
    if path.is_file():
        return get_file_hash(path)
    h = hashlib.sha256()
    if path.is_dir():
        for f in sorted(p for p in path.rglob("*") if p.is_file()):
            h.update(str(f.relative_to(path)).encode("utf-8"))
            h.update(get_file_hash(f).encode("ascii"))
    return h.hexdigest()


def _stage_nifti_gz(src: Path, dst: Path) -> Path:
    """Copy ``.nii.gz`` or gzip-compress ``.nii`` into ``dst`` (``*.nii.gz``)."""
    src = Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.name.lower().endswith(".nii.gz"):
        shutil.copy2(src, dst)
    else:
        with open(src, "rb") as fin, gzip.open(dst, "wb") as fout:
            shutil.copyfileobj(fin, fout)
    return dst


def _real_preprocess(kind: str, files: List[Path], normalize: bool, work: Path, models_dir: Path,
                     warnings: List[str], progress: ProgressFn, *,
                     localize: bool = True, use_cache: bool = True,
                     precomputed_seg: Optional[Path] = None,
                     device: Optional[str] = None) -> Tuple[Path, Optional[Path], bool]:
    """Returns ``(normalised_nifti, segmentation_or_None, normalisation_ran)``.  Unverified without weights."""
    if kind == "nifti" and not normalize and not localize:
        warnings.append("Localisation skipped: the input is centre-cropped instead of tumour-centred, "
                        "which can change the score.")
        progress(0.4, "Skipping preprocessing")
        return files[0], None, False

    effective_normalize = (kind == "dicom") or bool(normalize)
    input_hash = get_series_hash(files) if kind == "dicom" else get_file_hash(files[0])
    seg_ckpt_key = models_dir / "checkpoints" / "NPC_segment_T2WFS_v1.0.pt"
    precomputed_hash = (
        get_file_hash(Path(precomputed_seg))
        if precomputed_seg is not None and Path(precomputed_seg).is_file()
        else str(precomputed_seg or "")
    )
    cache_key = hashlib.sha256("|".join([
        PREPROCESS_CACHE_VERSION, kind, input_hash, f"norm={int(effective_normalize)}", f"loc={int(bool(localize))}",
        _dir_weights_hash(models_dir / "Normalization-T2w-fs"), _dir_weights_hash(seg_ckpt_key),
        f"precomputed={precomputed_hash}"
    ]).encode("utf-8")).hexdigest()
    hit = None
    if use_cache:
        hit = _get_preprocess_cache(cache_key)
    if hit is not None:
        c_nii, c_seg, c_ran, c_warn = hit
        out = work / "cached_preprocess"
        out.mkdir(exist_ok=True)
        nii = out / c_nii.name
        shutil.copy2(c_nii, nii)
        seg: Optional[Path] = None
        if c_seg is not None:
            seg = out / c_seg.name
            shutil.copy2(c_seg, seg)
        warnings.extend(c_warn)
        progress(0.4, "Using cached preprocessing")
        return nii, seg, c_ran

    try:
        _ensure_repo_paths()
        import cli_inference as cli                                # heavy imports: mnts, loctexthist, SimpleITK
        from mnts.mnts_logger import MNTSLogger
    except Exception as exc:
        raise ModelUnavailableError(f"Real mode needs the full pipeline dependencies: {exc}") from exc

    in_dir = work / "real_in"
    in_dir.mkdir(parents=True, exist_ok=True)
    if kind == "dicom":
        _stage_dicom(files, in_dir / INTERNAL_CASE_ID)
    else:
        _stage_nifti_gz(files[0], in_dir / f"{INTERNAL_CASE_ID}.nii.gz")

    warnings_new: List[str] = []
    nyul_dir, huang_dir, ran_norm = in_dir, None, False
    with MNTSLogger(str(work / "ui.log"), "npc_ui", verbose=False, keep_file=True, log_level="debug") as mlog:
        if effective_normalize:
            progress(0.15, "Converting / normalising")
            nyul_dir, huang_dir = cli.run_normalize(
                in_dir, work / "norm", cli._LOCTEXTHIST_ASSETS / "normalization_t2w.yaml",
                models_dir / "Normalization-T2w-fs", mlog)
            ran_norm = True
        seg_ckpt = models_dir / "checkpoints" / "NPC_segment_T2WFS_v1.0.pt"
        seg_path: Optional[Path] = None
        if precomputed_seg is not None and localize:
            progress(0.35, "Using precomputed segmentation")
            seg_path = _stage_nifti_gz(Path(precomputed_seg), work / "precomputed_seg.nii.gz")
        elif localize and seg_ckpt.is_file():
            progress(0.35, "Localising tumour")
            from loctexthist.config.loctexthistCFG import NPCSegmentControllerCFG
            cfg = NPCSegmentControllerCFG()
            cfg.run_mode, cfg.models_dir, cfg.sequence = "inference", str(models_dir), "T2WFS"
            if device is not None:
                if hasattr(cfg, "device"):
                    cfg.device = str(device)
                if hasattr(cfg, "solver_cfg") and hasattr(cfg.solver_cfg, "device"):
                    cfg.solver_cfg.device = str(device)
            # huang_dir may be None when NIfTI normalisation was skipped; run_localize synthesises a fallback mask.
            seg_dir = cli.run_localize(nyul_dir, huang_dir, work / "seg", cfg, mlog,
                                       models_dir=models_dir, sequence="T2WFS")
            segs = sorted(Path(seg_dir).glob("*.nii.gz"))
            seg_path = segs[0] if segs else None
        if seg_path is None:
            if not localize:
                warnings_new.append("Localisation skipped: the input is centre-cropped instead of tumour-centred, "
                                    "which can change the score.")
            else:
                warnings_new.append("No segmentation available: the input is centre-cropped instead of tumour-centred, "
                                    "which can change the score.")
    warnings.extend(warnings_new)
    niis = sorted(Path(nyul_dir).glob("*.nii*"))
    if not niis:
        raise RuntimeError("Normalisation produced no NIfTI output.")
    if use_cache:
        _set_preprocess_cache(cache_key, niis[0], seg_path, ran_norm, warnings_new)
    return niis[0], seg_path, ran_norm


# --------------------------------------------------------------------------------------------------
# Inference result cache (in-process LRU)
# --------------------------------------------------------------------------------------------------
_INFERENCE_CACHE: Dict[tuple, InferenceResult] = {}     # dict order == recency: first = least recently used
_INFERENCE_CACHE_MAX = 32
_INFERENCE_CACHE_LOCK = threading.Lock()                # guards the dict only, never held while inferring


def _copy_result(res: InferenceResult) -> InferenceResult:
    """Independent copy of ``res``: arrays, SimpleITK images, dicts and lists are duplicated, so mutating a
    returned result never alters the cached one, and a cached entry owns compact buffers instead of views into
    torch / larger arrays."""
    seg_image = res.segmentation_image
    norm_image = res.normalized_image
    if seg_image is not None or norm_image is not None:
        import SimpleITK as sitk
        if seg_image is not None:
            seg_image = sitk.Image(seg_image)
        if norm_image is not None:
            norm_image = sitk.Image(norm_image)
    return replace(
        res,
        raw_outputs=list(res.raw_outputs),
        warnings=list(res.warnings),
        volume=None if res.volume is None else res.volume.copy(),
        attention=None if res.attention is None else res.attention.copy(),
        segmentation=None if res.segmentation is None else res.segmentation.copy(),
        segmentation_image=seg_image,
        normalized_image=norm_image,
        dicom_tags=None if res.dicom_tags is None else dict(res.dicom_tags),
    )


def _get_inference_cache(key: tuple) -> Optional[InferenceResult]:
    """Return an independent copy of the cached result for ``key`` (marking it most recently used), or ``None``."""
    with _INFERENCE_CACHE_LOCK:
        cached = _INFERENCE_CACHE.pop(key, None)
        if cached is not None:
            _INFERENCE_CACHE[key] = cached                  # re-insert at the end = most recently used
    return None if cached is None else _copy_result(cached)   # outside the lock: stored entries are never mutated


def _set_inference_cache(key: tuple, result: InferenceResult) -> None:
    """Store an independent copy of ``result`` under ``key``; entries beyond the size limit are evicted, oldest first."""
    stored = _copy_result(result)                           # the caller keeps ``result`` and may modify it
    with _INFERENCE_CACHE_LOCK:
        _INFERENCE_CACHE.pop(key, None)
        _INFERENCE_CACHE[key] = stored
        while len(_INFERENCE_CACHE) > _INFERENCE_CACHE_MAX:
            del _INFERENCE_CACHE[next(iter(_INFERENCE_CACHE))]


# --------------------------------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------------------------------
def _score_case(kind: str, files: List[Path], *, normalize: bool, localize: bool,
                with_attention: bool, device: str, checkpoint, models_dir, case_name: Optional[str],
                series_uid: Optional[str], progress: ProgressFn,
                rai_dual_crop_inference: bool = False, lr_merge: bool = False,
                use_cache: bool = True, cache_results: bool = True,
                precomputed_seg: Optional[Path] = None) -> InferenceResult:
    """Score one case. ``files`` is ``[nifti]`` for kind ``"nifti"``, or the input files of one DICOM series for
    kind ``"dicom"``.

    A repeated request (same input content, checkpoint, device and options) is answered from the in-process result
    cache, skipping preprocessing and the forward pass; ``case_id`` and ``elapsed_s`` then describe this call."""
    import SimpleITK as sitk

    t0 = time.time()
    models_dir = Path(models_dir or DEFAULT_MODELS_DIR)
    warnings: List[str] = []
    if kind == "nifti":
        _validate_nifti(files[0])

    tmp_dir = _mkdtemp(prefix="npc_ui_")
    work = tmp_dir
    import torch
    try:
        progress(0.02, "Preparing input")
        name = case_name or (files[0].parent.name if kind == "dicom" else files[0].name.split(".")[0])
        reference: Optional[sitk.Image] = None     # input as read by SimpleITK: the original grid
        if kind == "dicom":
            series = list_dicom_series(files, work / "series")
            files = _select_series(series, series_uid).files
            reference = _read_dicom_series(files)
        input_hash = get_series_hash(files) if kind == "dicom" else get_file_hash(files[0])
        tags = _dicom_tags(files[0]) if kind == "dicom" else {"PatientID": name, "PatientName": "Anonymized"}

        dev = pick_device(device)
        net_check = Path(checkpoint or DEFAULT_CHECKPOINT)
        if not net_check.is_file():                                  # fail fast, before heavy work
            raise ModelUnavailableError(
                f"rAIdiologist checkpoint not found: {net_check}. Weights are NDA-gated.")
        seg_ckpt_key = models_dir / "checkpoints" / "NPC_segment_T2WFS_v1.0.pt"
        precomputed_hash = (
            get_file_hash(Path(precomputed_seg))
            if precomputed_seg is not None and Path(precomputed_seg).is_file()
            else str(precomputed_seg or "")
        )
        effective_normalize = (kind == "dicom") or bool(normalize)
        cache_key = (
            input_hash, str(dev), get_file_hash(net_check), bool(rai_dual_crop_inference),
            bool(lr_merge), bool(with_attention), effective_normalize, bool(localize),
            _dir_weights_hash(models_dir / "Normalization-T2w-fs"),
            _dir_weights_hash(seg_ckpt_key), f"precomputed={precomputed_hash}"
        )
        if use_cache and cache_results:
            cached = _get_inference_cache(cache_key)             # before preprocessing and before _INFER_LOCK
            if cached is not None:
                cached.case_id = name                            # same content may be uploaded under another file name
                cached.dicom_tags = tags
                cached.elapsed_s = time.time() - t0              # this call's latency; warnings stay those of the original run
                progress(1.0, "Using cached result")
                return cached
        nii, seg_path, ran_norm = _real_preprocess(
            kind, files, normalize, work, models_dir, warnings, progress,
            localize=localize, use_cache=use_cache, precomputed_seg=precomputed_seg,
            device=str(dev))

        progress(0.5, "Loading model")
        net = load_model(dev, checkpoint, rai_dual_crop_inference)
        progress(0.6, f"Running model on {dev}")
        tensor, seg_full, net_grid = _prepare_tensor(nii, seg_path)
        if (tensor.abs().sum(dim=(0, 1, 2, 3)) == 0).all():
            raise InputError("Image is empty after cropping / resampling.")
        tensor = tensor.to(dev)

        with _INFER_LOCK:
            try:
                net._dual_crop_mode = "shifted_16px" if rai_dual_crop_inference else "off"
            except AttributeError:
                pass
            fwd_kwargs = {"lr_merge": True} if lr_merge else {}
            try:
                out, attention = _forward(net, tensor, with_attention, **fwd_kwargs)
            except (RuntimeError, NotImplementedError) as exc:
                # Some ops are missing on MPS; retry on CPU once instead of failing the user.
                if dev.type != "mps":
                    raise
                warnings.append(f"MPS failed ({exc}); fell back to CPU.")
                dev = torch.device("cpu")
                net = load_model(dev, checkpoint, rai_dual_crop_inference)
                try:
                    net._dual_crop_mode = "shifted_16px" if rai_dual_crop_inference else "off"
                except AttributeError:
                    pass
                tensor = tensor.cpu()
                out, attention = _forward(net, tensor, with_attention, **fwd_kwargs)

        score, raw = _parse_scores(out)
        volume = tensor[0, 0, :, :, 1:].cpu().numpy().astype(np.float32) if with_attention else None
        segmentation = seg_full[:, :, 1:] if (with_attention and seg_full is not None) else None   # same slice drop as volume
        segmentation_image = None
        if seg_path is not None or seg_full is not None:
            if reference is None:
                reference = sitk.ReadImage(str(files[0]))
            if seg_path is not None:
                segmentation_image = resample_segmentation_to_reference(seg_path, reference)
            else:
                segmentation_image = inverse_map_segmentation(seg_full, net_grid, reference)
        progress(1.0, "Done")
        dual_crop_active = bool(
            getattr(net, "_dual_crop_mode", "off") == "shifted_16px"
            or getattr(net, "_dual_view_inference_enabled", lambda: False)()
        )
        result = InferenceResult(
            case_id=name, score=score, decision=score >= DECISION_THRESHOLD,
            device=str(dev), input_kind=kind, normalized=ran_norm, raw_outputs=raw,
            elapsed_s=time.time() - t0, input_hash=input_hash,
            warnings=warnings, volume=volume, attention=attention,
            dicom_tags=tags,
            normalized_image=sitk.ReadImage(str(nii)),
            segmentation=segmentation, segmentation_image=segmentation_image,
            dual_crop=dual_crop_active,
            lr_merge=bool(lr_merge),
        )
        # Keyed by the requested device: a result that fell back from MPS to CPU is also served to later MPS requests.
        if use_cache and cache_results:
            _set_inference_cache(cache_key, result)
        return result
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_inference(
    paths: Sequence[Union[str, Path]],
    *,
    normalize: bool = False,
    localize: bool = True,
    rai_dual_crop_inference: bool = False,
    lr_merge: bool = False,
    with_attention: bool = True,
    device: str = "auto",
    checkpoint: Optional[Union[str, Path]] = None,
    models_dir: Optional[Union[str, Path]] = None,
    case_name: Optional[str] = None,
    series_uid: Optional[str] = None,
    progress: Optional[ProgressFn] = None,
    use_cache: bool = True,
    cache_results: bool = True,
    precomputed_seg: Optional[Path] = None,
) -> InferenceResult:
    """Score one case.

    Args:
        paths: uploaded file(s)/folder/zip; NIfTI or DICOM is auto-detected. Several NIfTI files raise
            :class:`InputError`; use :func:`run_inference_batch` to score them as separate cases.
        normalize: for NIfTI input only.  ``False`` = input is assumed already normalised.  DICOM is always
            converted and normalised regardless of this flag.
        localize: run tumour localisation (segmentation) for a tumour-centred crop.  Independent of
            ``normalize``; when ``False`` (or no localisation weights), the volume is centre-cropped.
        rai_dual_crop_inference: enables D1 Approach 1a (locked unshifted (0,0) malignancy score +
            2-pass ±16 px replicate-padded Exact-RF attention heatmap, replacing legacy Concat dual-crop).
        lr_merge: enables patient left-right mirror merge (symmetric TTA): runs both original and L<->R
            mirrored orientations, averages logits, and merges flip-aligned attention maps. Works with both
            Original (``rai_dual_crop_inference=False``) and D1 (``rai_dual_crop_inference=True``).
        with_attention: also return the self-attention volume (slower, more memory).
        device: ``auto`` | ``cpu`` | ``cuda`` | ``mps``.
        series_uid: DICOM only.  UID of the series to score (from :func:`list_dicom_series`).  Required when the
            upload holds several series (:class:`InputError` otherwise); ignored for NIfTI.
    """
    tmp_dir = _mkdtemp(prefix="npc_ui_")
    try:
        kind, files = detect_input(paths, tmp_dir / "expand")
        if kind == "nifti" and len(files) > 1:
            raise InputError(f"{len(files)} NIfTI files given; this entry point scores one case at a time. "
                             "Use run_inference_batch for several cases.")
        return _score_case(kind, files, normalize=normalize, localize=localize,
                           rai_dual_crop_inference=rai_dual_crop_inference,
                           lr_merge=lr_merge,
                           with_attention=with_attention, device=device,
                           checkpoint=checkpoint, models_dir=models_dir, case_name=case_name,
                           series_uid=series_uid, progress=progress or (lambda f, m: None),
                           use_cache=use_cache, cache_results=cache_results,
                           precomputed_seg=precomputed_seg)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_inference_batch(
    paths: Sequence[Union[str, Path]],
    *,
    normalize: bool = False,
    localize: bool = True,
    rai_dual_crop_inference: bool = False,
    lr_merge: bool = False,
    with_attention: bool = True,
    device: str = "auto",
    checkpoint: Optional[Union[str, Path]] = None,
    models_dir: Optional[Union[str, Path]] = None,
    series_uid: Optional[str] = None,
    all_series: bool = False,
    include_non_t2w_fs: bool = False,
    progress: Optional[ProgressFn] = None,
    use_cache: bool = True,
    cache_results: bool = True,
    precomputed_seg: Optional[Path] = None,
) -> List[CaseOutcome]:
    """Score every case in ``paths``: one case per NIfTI file, or one DICOM series.

    ``all_series=True`` scores every T2w-fs series of a DICOM upload as its own case (each case only sees its own
    files).  The model is trained on T2w-fs images, so other series are NOT scored by default: they are reported as
    skipped outcomes.  ``include_non_t2w_fs=True`` scores them too, with a warning on the result.
    """
    report: ProgressFn = progress or (lambda f, m: None)
    outcomes: List[CaseOutcome] = []
    tmp_dir = _mkdtemp(prefix="npc_batch_")
    try:
        kind, files = detect_input(paths, tmp_dir / "expand")
        skipped: List[CaseOutcome] = []
        if kind == "dicom":
            if all_series:
                series = list_dicom_series(files, tmp_dir / "scan")
                cases = []
                for s in series:
                    name = f"{s.description or 'series'} (#{s.series_number or '?'})"
                    if s.is_t2w_fs or include_non_t2w_fs:
                        cases.append((name, s.files, s.uid, not s.is_t2w_fs))
                    else:
                        skipped.append(CaseOutcome(name=name, error="Skipped: series not identified as T2w-fs "
                                                                    "(the model is trained on T2w-fs images)."))
                if not cases:
                    raise InputError("No T2w-fs series found in the upload. Select a series explicitly or allow "
                                     "non-T2w-fs series.")
            else:
                cases = [("DICOM series", files, series_uid, False)]
        else:
            names = [f.name for f in files]
            # equal base names (e.g. the same file name in several folders): prefix the parent folder name
            cases = [(f"{f.parent.name}/{f.name}" if names.count(f.name) > 1 else f.name, [f], None, False)
                     for f in files]

        n = len(cases)
        for i, (name, case_files, uid, non_t2w) in enumerate(cases):
            def case_progress(frac: float, msg: str, i: int = i) -> None:
                report((i + frac) / n, f"[{i + 1}/{n}] {msg}")

            try:
                res = _score_case(kind, case_files, normalize=normalize, localize=localize,
                                  rai_dual_crop_inference=rai_dual_crop_inference,
                                  lr_merge=lr_merge,
                                  with_attention=with_attention,
                                  device=device, checkpoint=checkpoint, models_dir=models_dir, case_name=None,
                                  series_uid=uid, progress=case_progress, use_cache=use_cache,
                                  cache_results=cache_results, precomputed_seg=precomputed_seg)
                if non_t2w:
                    res = replace(res, warnings=list(res.warnings) + [
                        "This series was not identified as T2w-fs; the model is trained on T2w-fs images, so "
                        "the score may be unreliable."])
                outcomes.append(CaseOutcome(name=name, result=res, input_hash=res.input_hash))
            except ModelUnavailableError:
                raise
            except InputError as exc:
                outcomes.append(CaseOutcome(name=name, error=str(exc)))
            except Exception as exc:
                logger.exception("Case '%s' failed", name)
                outcomes.append(CaseOutcome(name=name, error=f"{type(exc).__name__}: {exc}"))
        outcomes.extend(skipped)
        report(1.0, "Done")
        return outcomes
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

def export_segmentation(res: InferenceResult, path: Union[str, Path]) -> Path:
    """Write the tumour mask as NIfTI (``.nii`` / ``.nii.gz``) on the ORIGINAL input grid of ``res``."""
    import SimpleITK as sitk
    if res.segmentation_image is None:
        raise ValueError("No segmentation to export (no localisation model available).")
    path = Path(path)
    if not _is_nifti(path):
        raise ValueError(f"Segmentation must be written as .nii or .nii.gz, got '{path.name}'.")
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(res.segmentation_image, str(path))
    return path
