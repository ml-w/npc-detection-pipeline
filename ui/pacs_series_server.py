"""Lazy on-demand PACS slice server for the Streamlit self-attention viewer.

Serves individual axial MRI, self-attention, and tumour segmentation slices as
raw binary frames through Streamlit's ``/media/<filename>`` endpoint without
upfront full-volume rendering, with bounded LRU eviction and an inline base64
fallback when Tornado's ``MediaFileHandler`` storage is uninitialized.
"""
from __future__ import annotations

import base64
import hashlib
import re
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from attention_render import axial_view  # noqa: E402

PACS_URL_PREFIX = "npc_pacs"
PACS_OCTET_MIME = "application/octet-stream"

_MAX_CASES = 6
_MAX_SLICE_CACHE_PER_CASE = 256
_WINDOW_PRESETS: dict[str, tuple[int, int]] = {
    "default": (25, 99),
    "wide": (1, 99),
    "soft": (10, 95),
}

_CASE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_CHANNEL_RE = re.compile(r"^(?:mri|seg|attn_mean|attn_max|attn_head_(\d+))$")
_SLICE_IDX_RE = re.compile(r"^\d+$")

_STORE_LOCK = threading.RLock()
_HOOK_LOCK = threading.Lock()


@dataclass
class _CaseEntry:
    case_key: str
    rid: str
    volume: np.ndarray
    attention: Optional[np.ndarray]
    segmentation: Optional[np.ndarray]
    n_slices: int
    n_layers: int
    height: int
    width: int
    vol_min: float
    vol_max: float
    lock: threading.Lock = field(default_factory=threading.Lock)
    _attn_cache: dict[str, np.ndarray] = field(default_factory=dict)
    _slice_cache: OrderedDict[tuple[str, int], bytes] = field(default_factory=OrderedDict)

    def clear_caches(self) -> None:
        with self.lock:
            self._attn_cache.clear()
            self._slice_cache.clear()

    def get_or_compute_attn(self, channel: str) -> np.ndarray:
        """Lazily compute and cache a case-wide uint8 normalized attention volume."""
        cached = self._attn_cache.get(channel)
        if cached is not None:
            return cached
        if self.attention is None:
            raise KeyError(f"Attention unavailable for case {self.case_key}")

        if channel == "attn_mean":
            reduced = self.attention.mean(axis=0, dtype=np.float32)
        elif channel == "attn_max":
            reduced = self.attention.max(axis=0)
        else:
            match = _CHANNEL_RE.match(channel)
            if match is None or match.group(1) is None:
                raise KeyError(f"Unknown attention channel: {channel}")
            head = int(match.group(1))
            if head < 0 or head >= self.n_layers:
                raise KeyError(
                    f"Attention layer {head} out of range [0, {self.n_layers})"
                )
            reduced = self.attention[head]

        norm_u8 = _normalize_attn_u8(reduced)
        self._attn_cache[channel] = norm_u8
        return norm_u8


_CASES: OrderedDict[str, _CaseEntry] = OrderedDict()


def _make_case_key(rid: str) -> str:
    """Build a collision-free, URL-safe token that never contains '__'."""
    raw = str(rid)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", raw)
    slug = re.sub(r"_+", "_", slug).strip("_-")[:48] or "case"
    return f"{slug}-{digest}"


def _normalize_attn_u8(amap: np.ndarray) -> np.ndarray:
    """Normalize an (H, W, S) attention array case-wide into uint8 [0, 255]."""
    amap_f = np.asarray(amap, dtype=np.float32)
    finite = np.isfinite(amap_f)
    if not np.any(finite):
        return np.zeros(amap_f.shape, dtype=np.uint8)
    vals = amap_f[finite]
    lo = float(vals.min())
    hi = float(vals.max())
    if hi <= lo:
        return np.zeros(amap_f.shape, dtype=np.uint8)
    clean = np.where(finite, amap_f, lo)
    scaled = np.clip((clean - lo) / (hi - lo), 0.0, 1.0)
    return np.rint(scaled * 255.0).astype(np.uint8)


def _quantize_mri_slice(
    sl: np.ndarray, vol_min: float, vol_max: float, *, dtype: Any, max_val: float
) -> bytes:
    """Linearly quantize a 2D MRI slice from [vol_min, vol_max] into [0, max_val]."""
    if vol_max <= vol_min:
        return np.zeros(sl.shape, dtype=dtype).tobytes()
    sl_f = np.asarray(sl, dtype=np.float64)
    clean = np.where(np.isfinite(sl_f), sl_f, vol_min)
    norm = np.clip((clean - vol_min) / (vol_max - vol_min), 0.0, 1.0)
    return np.rint(norm * max_val).astype(dtype).tobytes()


def _compute_window_norm_defaults(
    finite_vals: np.ndarray, vol_min: float, vol_max: float
) -> dict[str, list[float]]:
    """Map percentile window presets to normalized [0.0, 1.0] bounds."""
    if finite_vals.size == 0 or vol_max <= vol_min:
        return {name: [0.0, 1.0] for name in _WINDOW_PRESETS}

    span = vol_max - vol_min
    pct_values = sorted({p for pair in _WINDOW_PRESETS.values() for p in pair})
    computed = np.percentile(finite_vals, pct_values)
    pct_map = dict(zip(pct_values, computed))

    defaults: dict[str, list[float]] = {}
    for name, (p_lo, p_hi) in _WINDOW_PRESETS.items():
        lo_raw = float(pct_map[p_lo])
        hi_raw = float(pct_map[p_hi])
        lo_norm = max(0.0, min(1.0, (lo_raw - vol_min) / span))
        hi_norm = max(0.0, min(1.0, (hi_raw - vol_min) / span))
        if not np.isfinite(lo_norm) or not np.isfinite(hi_norm) or hi_norm <= lo_norm:
            defaults[name] = [0.0, 1.0]
        else:
            defaults[name] = [float(lo_norm), float(hi_norm)]
    return defaults


def parse_pacs_filename(filename: str) -> Optional[tuple[str, str, int]]:
    """Parse ``npc_pacs__<caseKey>__<channel>__<z>.bin`` into ``(case_key, channel, z)``."""
    if not isinstance(filename, str):
        return None
    prefix_token = f"{PACS_URL_PREFIX}__"
    if not filename.startswith(prefix_token) or not filename.endswith(".bin"):
        return None

    stem = filename[:-4]
    parts = stem.split("__")
    if len(parts) != 4:
        return None

    prefix, case_key, channel, z_str = parts
    if prefix != PACS_URL_PREFIX:
        return None
    if not _CASE_KEY_RE.match(case_key):
        return None
    if not _CHANNEL_RE.match(channel):
        return None
    if not _SLICE_IDX_RE.match(z_str):
        return None

    return case_key, channel, int(z_str)


def _resolve_media_storage() -> Any:
    """Locate Streamlit's active MediaFileStorage across Tornado (<=1.54) and Starlette (>=1.55)."""
    try:
        from streamlit.web.server.media_file_handler import MediaFileHandler

        storage = getattr(MediaFileHandler, "_storage", None)
        if storage is not None:
            return storage
    except Exception:
        pass
    try:
        from streamlit.runtime import Runtime

        if Runtime.exists():
            mgr = getattr(Runtime.instance(), "media_file_mgr", None)
            storage = getattr(mgr, "_storage", None)
            if storage is not None:
                return storage
    except Exception:
        pass
    return None


def install_pacs_media_hook() -> bool:
    """Install a thread-safe, idempotent interceptor on Streamlit's active ``MediaFileStorage``."""
    try:
        from streamlit.runtime.media_file_storage import (
            MediaFileKind,
            MediaFileStorageError,
        )
        from streamlit.runtime.memory_media_file_storage import MemoryFile
    except Exception:
        return False

    with _HOOK_LOCK:
        storage = _resolve_media_storage()
        if storage is None:
            return False

        orig_get_file = getattr(storage, "get_file", None)
        if orig_get_file is None:
            return False
        if getattr(orig_get_file, "_npc_pacs_wrapped", False):
            return True

        def _pacs_get_file(filename: str) -> MemoryFile:
            parsed = parse_pacs_filename(filename)
            if parsed is not None:
                case_key, channel, slice_idx = parsed
                try:
                    payload, mime = get_pacs_slice_bytes(case_key, channel, slice_idx)
                except KeyError as exc:
                    raise MediaFileStorageError(
                        f"PACS slice not found for '{filename}': {exc}"
                    ) from exc
                return MemoryFile(
                    content=payload,
                    mimetype=mime,
                    kind=MediaFileKind.MEDIA,
                    filename=filename,
                )
            return orig_get_file(filename)

        _pacs_get_file._npc_pacs_wrapped = True  # type: ignore[attr-defined]
        storage.get_file = _pacs_get_file
        return True


def _build_inline_fallback(entry: _CaseEntry) -> dict[str, Any]:
    """Encode compact uint8 base64 slice payloads when Tornado media storage is absent."""
    mri_u8: list[str] = []
    for z in range(entry.n_slices):
        raw_mri = _quantize_mri_slice(
            axial_view(entry.volume, z),
            entry.vol_min,
            entry.vol_max,
            dtype=np.uint8,
            max_val=255.0,
        )
        mri_u8.append(base64.b64encode(raw_mri).decode("ascii"))

    attn_mean_u8: Optional[list[str]] = None
    if entry.attention is not None:
        with entry.lock:
            mean_vol = entry.get_or_compute_attn("attn_mean")
        attn_mean_u8 = [
            base64.b64encode(
                np.ascontiguousarray(axial_view(mean_vol, z)).tobytes()
            ).decode("ascii")
            for z in range(entry.n_slices)
        ]

    seg_u8: Optional[list[str]] = None
    if entry.segmentation is not None and np.any(entry.segmentation > 0):
        seg_u8 = [
            base64.b64encode(
                ((axial_view(entry.segmentation, z) > 0).astype(np.uint8) * 255).tobytes()
            ).decode("ascii")
            for z in range(entry.n_slices)
        ]

    return {
        "mri_u8": mri_u8,
        "attn_mean_u8": attn_mean_u8,
        "seg_u8": seg_u8,
    }


def register_pacs_case(rid: str, res: Any) -> dict:
    """Register a 3D inference result for lazy slice serving and return its manifest."""
    raw_vol = getattr(res, "volume", None)
    if raw_vol is None:
        raise ValueError("InferenceResult.volume must not be None")
    vol = np.asarray(raw_vol)
    if vol.ndim != 3 or vol.shape[-1] <= 0:
        raise ValueError(f"Expected 3D non-empty volume, got shape {vol.shape}")

    raw_attn = getattr(res, "attention", None)
    attn: Optional[np.ndarray] = None
    if raw_attn is not None:
        attn_arr = np.asarray(raw_attn)
        if attn_arr.ndim == 4 and attn_arr.shape[0] > 0:
            if attn_arr.shape[1:] != vol.shape:
                raise ValueError(
                    f"Attention spatial shape {attn_arr.shape[1:]} does not match volume {vol.shape}"
                )
            attn = attn_arr

    raw_seg = getattr(res, "segmentation", None)
    seg: Optional[np.ndarray] = None
    if raw_seg is not None:
        seg_arr = np.asarray(raw_seg)
        if seg_arr.shape != vol.shape:
            raise ValueError(
                f"Segmentation shape {seg_arr.shape} does not match volume {vol.shape}"
            )
        seg = seg_arr

    n_slices = int(vol.shape[-1])
    n_layers = int(attn.shape[0]) if attn is not None else 0
    has_attention = attn is not None
    h, w = axial_view(vol, 0).shape
    height, width = int(h), int(w)

    finite_vals = vol[np.isfinite(vol)]
    if finite_vals.size > 0:
        vol_min = float(np.float32(finite_vals.min()))
        vol_max = float(np.float32(finite_vals.max()))
    else:
        vol_min = 0.0
        vol_max = 0.0

    window_norm_defaults = _compute_window_norm_defaults(finite_vals, vol_min, vol_max)

    if seg is not None:
        seg_counts = (seg > 0).sum(axis=(0, 1))
        seg_slices = [int(z) for z in np.flatnonzero(seg_counts > 0)]
        has_seg = len(seg_slices) > 0
        peak_tumour_slice = int(np.argmax(seg_counts)) if has_seg else None
    else:
        seg_slices = []
        has_seg = False
        peak_tumour_slice = None

    default_slice = peak_tumour_slice if peak_tumour_slice is not None else n_slices // 2

    if has_attention and attn is not None:
        slice_attn_means = np.mean(
            np.where(np.isfinite(attn), attn, 0.0),
            axis=(0, 1, 2),
            dtype=np.float64,
        )
        peak_attn_slice = (
            int(np.argmax(slice_attn_means))
            if np.any(np.isfinite(attn))
            else n_slices // 2
        )
    else:
        peak_attn_slice = n_slices // 2

    case_key = _make_case_key(rid)
    entry = _CaseEntry(
        case_key=case_key,
        rid=str(rid),
        volume=vol,
        attention=attn,
        segmentation=seg,
        n_slices=n_slices,
        n_layers=n_layers,
        height=height,
        width=width,
        vol_min=vol_min,
        vol_max=vol_max,
    )

    with _STORE_LOCK:
        prev = _CASES.pop(case_key, None)
        if prev is not None:
            prev.clear_caches()
        _CASES[case_key] = entry
        _CASES.move_to_end(case_key)
        while len(_CASES) > _MAX_CASES:
            _, evicted = _CASES.popitem(last=False)
            evicted.clear_caches()

    hooked = install_pacs_media_hook()
    transport = "lazy_http" if hooked else "inline_fallback"
    inline_fallback = None if transport == "lazy_http" else _build_inline_fallback(entry)

    return {
        "caseKey": case_key,
        "caseId": str(getattr(res, "case_id", rid)),
        "nSlices": n_slices,
        "nLayers": n_layers,
        "width": width,
        "height": height,
        "defaultSlice": int(default_slice),
        "peakTumourSlice": peak_tumour_slice,
        "peakAttnSlice": int(peak_attn_slice),
        "segSlices": seg_slices,
        "hasSeg": has_seg,
        "hasAttention": has_attention,
        "volMin": vol_min,
        "volMax": vol_max,
        "windowPresets": {name: list(pct) for name, pct in _WINDOW_PRESETS.items()},
        "windowNormDefaults": window_norm_defaults,
        "transport": transport,
        "urlPrefix": PACS_URL_PREFIX,
        "inlineFallback": inline_fallback,
    }


def evict_pacs_case(rid: str) -> None:
    """Immediately remove a registered case and its cached arrays from the store."""
    key = _make_case_key(rid)
    with _STORE_LOCK:
        entry = _CASES.pop(key, None)
        if entry is None and isinstance(rid, str):
            entry = _CASES.pop(rid, None)
    if entry is not None:
        entry.clear_caches()


def clear_pacs_store() -> None:
    """Remove all registered cases and cached slice/attention buffers."""
    with _STORE_LOCK:
        entries = list(_CASES.values())
        _CASES.clear()
    for entry in entries:
        entry.clear_caches()


def get_pacs_slice_bytes(case_key: str, channel: str, slice_idx: int) -> tuple[bytes, str]:
    """Compute (or return cached) binary payload and MIME type for one slice/channel."""
    if isinstance(slice_idx, bool) or not isinstance(slice_idx, (int, np.integer)):
        raise KeyError(f"Invalid slice index: {slice_idx!r}")
    z = int(slice_idx)

    if not isinstance(channel, str) or _CHANNEL_RE.match(channel) is None:
        raise KeyError(f"Unknown channel: {channel!r}")

    with _STORE_LOCK:
        entry = _CASES.get(case_key)
        if entry is None:
            raise KeyError(f"Unknown case_key: {case_key!r}")
        _CASES.move_to_end(case_key)

    if z < 0 or z >= entry.n_slices:
        raise KeyError(f"Slice index {z} out of range [0, {entry.n_slices})")

    cache_key = (channel, z)
    with entry.lock:
        cached = entry._slice_cache.get(cache_key)
        if cached is not None:
            entry._slice_cache.move_to_end(cache_key)
            return cached, PACS_OCTET_MIME

        if channel == "mri":
            payload = _quantize_mri_slice(
                axial_view(entry.volume, z),
                entry.vol_min,
                entry.vol_max,
                dtype="<u2",
                max_val=65535.0,
            )
        elif channel == "seg":
            if entry.segmentation is None:
                raise KeyError(f"Segmentation unavailable for case {case_key!r}")
            seg_slice = axial_view(entry.segmentation, z)
            payload = ((seg_slice > 0).astype(np.uint8) * 255).tobytes()
        else:
            attn_vol = entry.get_or_compute_attn(channel)
            payload = np.ascontiguousarray(axial_view(attn_vol, z)).tobytes()

        entry._slice_cache[cache_key] = payload
        entry._slice_cache.move_to_end(cache_key)
        while len(entry._slice_cache) > _MAX_SLICE_CACHE_PER_CASE:
            entry._slice_cache.popitem(last=False)

    return payload, PACS_OCTET_MIME
