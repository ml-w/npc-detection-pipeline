import os
import tempfile
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Union

def reduce_attention(attention: np.ndarray, mode: str = "mean", head: int = 0) -> np.ndarray:
    """(L, H, W, S) -> (H, W, S) float32 by mean | max | head (layer index)."""
    if mode == "mean":
        return attention.mean(axis=0).astype(np.float32)
    if mode == "max":
        return attention.max(axis=0).astype(np.float32)
    if mode == "head":
        return attention[head].astype(np.float32)
    raise ValueError(f"Unknown reduce mode: {mode}")

def axial_view(vol3d: np.ndarray, k: int) -> np.ndarray:
    """Axial slice k of an (H, W, S) RAS+ array, anterior up and patient-right on the image left."""
    # Matches Streamlit: vol3d[:, :, k].T[::-1, ::-1]
    return np.ascontiguousarray(vol3d[:, :, k].T[::-1, ::-1])

def jet_lut() -> np.ndarray:
    """(256, 3) uint8 JET table: r=clip(1.5-|4x-3|), g=clip(1.5-|4x-2|), b=clip(1.5-|4x-1|)."""
    x = np.linspace(0, 1, 256)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], axis=1) * 255).astype(np.uint8)

def window_bounds(volume: np.ndarray, pct: Tuple[float, float] = (25, 99)) -> Tuple[float, float]:
    """Calculate window bounds. Fallback to (min, max) if lo == hi."""
    if volume.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(volume, pct)
    if hi <= lo:
        lo, hi = float(volume.min()), float(volume.max())
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)

def normalize_attention(attention: np.ndarray, mode: str = "mean", head: int = 0) -> np.ndarray:
    """(L, H, W, S) -> (H, W, S) float32 in [0, 1]."""
    amap = reduce_attention(attention, mode, head)
    lo, hi = amap.min(), amap.max()
    if hi > lo:
        return ((amap - lo) / (hi - lo)).astype(np.float32)
    return np.zeros(amap.shape, dtype=np.float32)

def contour_mask(seg2d: np.ndarray) -> np.ndarray:
    """Boundary of a 2D binary mask using 4-neighbor erosion (pure numpy)."""
    if not np.any(seg2d > 0.5):
        return np.zeros(seg2d.shape, dtype=bool)
    mask = seg2d > 0.5
    # 4-neighbor erosion
    eroded = np.copy(mask)
    eroded[1:, :] &= mask[:-1, :]
    eroded[:-1, :] &= mask[1:, :]
    eroded[:, 1:] &= mask[:, :-1]
    eroded[:, :-1] &= mask[:, 1:]
    return mask & ~eroded

def compose_slice(
    volume: np.ndarray,
    attn_norm: np.ndarray,
    k: int,
    window: Tuple[float, float],
    *,
    segmentation: Optional[np.ndarray] = None,
    threshold: Tuple[int, int] = (40, 255),
    alpha: float = 0.5,
    contour: bool = True,
    contour_rgb: Tuple[int, int, int] = (255, 255, 0)
) -> np.ndarray:
    """Compose one axial slice as RGB uint8."""
    bg_slice = axial_view(volume, k)
    lo, hi = window
    base = np.clip((bg_slice - lo) / (hi - lo), 0, 1)
    base_rgb = (np.stack([base] * 3, axis=-1) * 255).astype(np.float32)

    attn_slice = axial_view(attn_norm, k)
    thr0, thr1 = threshold[0] / 255.0, threshold[1] / 255.0
    t = np.clip((attn_slice - thr0) / (thr1 - thr0 + 1e-8), 0, 1)
    
    lut = jet_lut()
    indices = (t * 255).round().astype(np.int32)
    colour_rgb = lut[indices].astype(np.float32)
    
    w = (t * alpha).reshape(t.shape + (1,))
    rgb = base_rgb * (1 - w) + colour_rgb * w
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    if contour and segmentation is not None:
        seg_slice = axial_view(segmentation, k)
        c_mask = contour_mask(seg_slice)
        rgb[c_mask] = contour_rgb

    return rgb

def compose_grid(
    volume: np.ndarray,
    attn_norm: np.ndarray,
    window: Tuple[float, float],
    *,
    segmentation: Optional[np.ndarray] = None,
    cols: int = 5,
    pad: int = 2,
    labels: bool = True,
    **kw
) -> np.ndarray:
    """Tile all slices into a grid."""
    slices = []
    # volume shape is (H, W, S). Slices are k=0..S-1. 
    # Streamlit drops slice 0, so we follow: k=1..S-1
    n_slices = volume.shape[-1]
    for k in range(volume.shape[-1]):
        sl = compose_slice(volume, attn_norm, k, window, segmentation=segmentation, **kw)
        if labels:
            img = Image.fromarray(sl)
            draw = ImageDraw.Draw(img)
            draw.text((2, 2), str(k), fill=(255, 255, 255))
            sl = np.array(img)
        slices.append(sl)

    if not slices:
        return np.zeros((10, 10, 3), dtype=np.uint8)

    h, w, _ = slices[0].shape
    rows = int(np.ceil(len(slices) / cols))
    grid_h = rows * h + (rows - 1) * pad
    grid_w = cols * w + (cols - 1) * pad
    grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)

    for idx, sl in enumerate(slices):
        r, c = divmod(idx, cols)
        y, x = r * (h + pad), c * (w + pad)
        grid[y : y + h, x : x + w] = sl

    return grid

def save_attention_pngs(
    volume: np.ndarray,
    attention: np.ndarray,
    out_dir: Union[str, Path],
    *,
    segmentation: Optional[np.ndarray] = None,
    reduce: str = "mean",
    contour: bool = True,
    **kw
) -> Dict[str, Union[Path, List[Path]]]:
    """Write grid and per-slice PNGs."""
    if volume is None or attention is None:
        raise ValueError("volume and attention must not be None")
    if attention.ndim != 4:
        raise ValueError(f"attention must be 4D (L,H,W,S), got {attention.ndim}D")
    if attention.shape[1:] != volume.shape:
        raise ValueError(f"attention spatial shape {attention.shape[1:]} must match volume {volume.shape}")

    out_dir = Path(out_dir)
    attn_dir = out_dir / "attention"
    attn_dir.mkdir(parents=True, exist_ok=True)

    attn_norm = normalize_attention(attention, mode=reduce)
    window = window_bounds(volume)

    # Grid
    grid_arr = compose_grid(volume, attn_norm, window, segmentation=segmentation, contour=contour, **kw)
    grid_path = out_dir / "attention_grid.png"
    with tempfile.NamedTemporaryFile(suffix=".png", dir=str(out_dir), delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        Image.fromarray(grid_arr).save(tmp_path)
        os.replace(tmp_path, grid_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    # Slices
    slice_paths = []
    for k in range(volume.shape[-1]):
        sl_arr = compose_slice(volume, attn_norm, k, window, segmentation=segmentation, contour=contour, **kw)
        sl_path = attn_dir / f"slice_{k:02d}.png"
        with tempfile.NamedTemporaryFile(suffix=".png", dir=str(attn_dir), delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            Image.fromarray(sl_arr).save(tmp_path)
            os.replace(tmp_path, sl_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        slice_paths.append(sl_path)

    return {"grid": grid_path, "slices": slice_paths, "slices_dir": attn_dir}

