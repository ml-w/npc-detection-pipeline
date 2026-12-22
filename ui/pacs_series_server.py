"""Lazy on-demand PACS slice server for the Streamlit self-attention viewer.

Serves individual axial MRI, self-attention, and tumour segmentation slices as
raw binary frames through Streamlit's ``/media/<filename>`` endpoint without
upfront full-volume rendering, with bounded LRU eviction and an inline base64
fallback when Tornado's ``MediaFileHandler`` storage is uninitialized.
"""
from __future__ import annotations

import base64
import hashlib
import math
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


_BASE_ATTN_GRID: tuple[int, int] = (8, 8)
_D1_CNN_STRIDE = 32
_D1_SHIFTS: tuple[tuple[int, int], ...] = ((-16, -16), (16, 16))


def _adaptive_pool_centers(n_in: int, n_out: int, img_size: int) -> list[float]:
    """Exact receptive-field center coordinates for ``AdaptiveMaxPool(n_in -> n_out)``."""
    n_in = max(1, int(n_in))
    n_out = max(1, int(n_out))
    stride = float(img_size) / float(n_in)
    return [
        0.5 * (math.floor(i * n_in / n_out) + math.ceil((i + 1) * n_in / n_out)) * stride
        for i in range(n_out)
    ]


def _dedup_sorted_coords(coords: list[float], limit: float, tol: float = 0.5) -> list[float]:
    """Deduplicate sorted 1D coordinates within ``tol`` px, clamped strictly inside ``(0, limit)``."""
    valid = sorted(c for c in coords if 0.0 < c < limit)
    if not valid:
        return []
    out = [valid[0]]
    for c in valid[1:]:
        if c - out[-1] > tol:
            out.append(c)
    return out


def _nearest_index(coords: list[float], val: float, tol: float = 0.5) -> Optional[int]:
    for idx, c in enumerate(coords):
        if abs(c - val) <= tol:
            return idx
    return None


def _fmt_px(val: float) -> str:
    return str(int(round(val))) if abs(val - round(val)) < 0.05 else f"{val:.1f}"


def compute_attention_grid(
    width: int,
    height: int,
    *,
    dual_crop: bool = False,
    lr_merge: bool = False,
    base_grid: tuple[int, int] = _BASE_ATTN_GRID,
    cnn_stride: int = _D1_CNN_STRIDE,
    shifts: tuple[tuple[int, int], ...] = _D1_SHIFTS,
) -> dict[str, Any]:
    """Compute the effective self-attention resolution grid in ``axial_view`` display pixels.

    Takes into account the active inference options:
    - Standard (``dual_crop=False``): uniform ``8x8`` trilinear token grid (``40x40 px`` on ``320x320``).
      Enabling ``lr_merge`` mirrors the patient L<->R axis onto the same ``8x8`` cells.
    - D1 (``dual_crop=True``): exact ``AdaptiveMaxPool(n_in -> 8)`` receptive-field centers shifted by
      ``(-16, -16)`` and ``(+16, +16)``, yielding a ``10x10`` CNN-stride lattice (``32x32 px`` on
      ``320x320``) with ``92/100`` directly sampled RF cells (8 off-diagonal interpolated cells).
    - D1 + L<->R merge (``dual_crop=True, lr_merge=True``): mirrored passes cover the remaining
      off-diagonal quadrants, achieving ``100/100`` directly sampled ``32x32 px`` RF cells.
    """
    w = max(1, int(width))
    h = max(1, int(height))
    base_cols = max(1, int(base_grid[0]))
    base_rows = max(1, int(base_grid[1]))
    dual = bool(dual_crop)
    lr = bool(lr_merge)

    x_edges: list[float]
    y_edges: list[float]
    interpolated_cells: list[list[int]] = []

    if dual:
        # In axial_view(vol3d, k) = vol3d[:, :, k].T[::-1, ::-1]:
        #   display X (width)  <- raw H axis (patient L<->R, flipped by lr_merge)
        #   display Y (height) <- raw W axis (patient A<->P)
        n_in_x = max(1, w // max(1, int(cnn_stride)))
        n_in_y = max(1, h // max(1, int(cnn_stride)))
        base_h = _adaptive_pool_centers(n_in_x, base_cols, w)
        base_w = _adaptive_pool_centers(n_in_y, base_rows, h)

        pass_axes: list[tuple[list[float], list[float]]] = []
        all_cx: list[float] = []
        all_cy: list[float] = []
        for dy, dx in shifts:
            # _resample_exact_rf places centers at base_h - dy, base_w - dx in raw (H, W) space;
            # axial_view maps raw c -> size - c.
            disp_xs = [float(w) - (ch - float(dy)) for ch in base_h]
            disp_ys = [float(h) - (cw - float(dx)) for cw in base_w]
            pass_axes.append((disp_xs, disp_ys))
            all_cx.extend(disp_xs)
            all_cy.extend(disp_ys)
            if lr:
                mir_xs = [float(w) - x for x in disp_xs]
                pass_axes.append((mir_xs, disp_ys))
                all_cx.extend(mir_xs)

        cx = _dedup_sorted_coords(all_cx, float(w))
        cy = _dedup_sorted_coords(all_cy, float(h))

        if len(cx) >= 2 and len(cy) >= 2:
            cols = len(cx)
            rows = len(cy)
            x_edges = [0.0] + [0.5 * (cx[i] + cx[i + 1]) for i in range(cols - 1)] + [float(w)]
            y_edges = [0.0] + [0.5 * (cy[j] + cy[j + 1]) for j in range(rows - 1)] + [float(h)]

            sampled: set[tuple[int, int]] = set()
            for disp_xs, disp_ys in pass_axes:
                x_idxs = [idx for x in disp_xs if (idx := _nearest_index(cx, x)) is not None]
                y_idxs = [idx for y in disp_ys if (idx := _nearest_index(cy, y)) is not None]
                for xi in x_idxs:
                    for yi in y_idxs:
                        sampled.add((xi, yi))
            for xi in range(cols):
                for yi in range(rows):
                    if (xi, yi) not in sampled:
                        interpolated_cells.append([xi, yi])
        else:
            cols = base_cols
            rows = base_rows
            x_edges = [float(i * w) / cols for i in range(cols + 1)]
            y_edges = [float(j * h) / rows for j in range(rows + 1)]
    else:
        cols = base_cols
        rows = base_rows
        x_edges = [float(i * w) / cols for i in range(cols + 1)]
        y_edges = [float(j * h) / rows for j in range(rows + 1)]

    total_cells = cols * rows
    direct_cells = max(0, total_cells - len(interpolated_cells))
    cell_w = float(w) / float(cols)
    cell_h = float(h) / float(rows)

    if dual and lr:
        mode_label = "D1 ±16 px + L↔R"
        detail = f"{mode_label} · {direct_cells}/{total_cells} RF"
    elif dual:
        mode_label = "D1 ±16 px Exact-RF"
        detail = f"{mode_label} · {direct_cells}/{total_cells} RF"
    elif lr:
        mode_label = f"Standard {cols}×{rows} + L↔R"
        detail = f"{mode_label}"
    else:
        mode_label = f"Standard {cols}×{rows}"
        detail = f"{mode_label}"

    summary = f"{cols}×{rows} · {_fmt_px(cell_w)}×{_fmt_px(cell_h)} px/cell ({detail})"

    return {
        "cols": cols,
        "rows": rows,
        "xEdges": [round(v, 3) for v in x_edges],
        "yEdges": [round(v, 3) for v in y_edges],
        "cellWidthPx": round(cell_w, 3),
        "cellHeightPx": round(cell_h, 3),
        "directCells": direct_cells,
        "totalCells": total_cells,
        "interpolatedCells": interpolated_cells,
        "dualCrop": dual,
        "lrMerge": lr,
        "modeLabel": mode_label,
        "summary": summary,
    }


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

    attention_grid = compute_attention_grid(
        width,
        height,
        dual_crop=bool(getattr(res, "dual_crop", False)),
        lr_merge=bool(getattr(res, "lr_merge", False)),
    )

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
        "attentionGrid": attention_grid,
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
