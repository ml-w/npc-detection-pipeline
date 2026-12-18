import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw

SUPPORTED_COLORMAPS = ("jet", "turbo", "inferno")
_LUT_CACHE: Dict[str, np.ndarray] = {}

# Standard 15-stop Inferno RGB anchor points (0..1) interpolated to 256 entries via numpy.
_INFERNO_STOPS = np.array(
    [
        [0.001462, 0.000466, 0.013866],
        [0.046915, 0.030324, 0.150164],
        [0.142378, 0.046242, 0.308553],
        [0.258234, 0.038571, 0.406205],
        [0.371758, 0.072579, 0.432005],
        [0.483978, 0.114412, 0.436606],
        [0.596566, 0.157307, 0.404633],
        [0.707797, 0.205456, 0.345005],
        [0.807586, 0.268393, 0.268961],
        [0.889140, 0.348430, 0.184053],
        [0.949217, 0.449852, 0.097419],
        [0.983041, 0.571880, 0.037277],
        [0.990681, 0.708944, 0.094726],
        [0.964894, 0.854866, 0.296605],
        [0.988362, 0.998364, 0.644924],
    ],
    dtype=np.float64,
)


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
    """(256, 3) uint8 JET table (cached, read-only)."""
    cached = _LUT_CACHE.get("jet")
    if cached is not None:
        return cached
    x = np.linspace(0, 1, 256)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    lut = (np.stack([r, g, b], axis=1) * 255).astype(np.uint8)
    lut.setflags(write=False)
    _LUT_CACHE["jet"] = lut
    return lut


def turbo_lut() -> np.ndarray:
    """(256, 3) uint8 Google Turbo colormap (Anton Mikhailov 5th-degree polynomial, cached, read-only)."""
    cached = _LUT_CACHE.get("turbo")
    if cached is not None:
        return cached
    x = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    r = (0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943)))))
    g = (0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604)))))
    b = (0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973)))))
    lut = np.round(np.clip(np.stack([r, g, b], axis=1), 0.0, 1.0) * 255.0).astype(np.uint8)
    lut.setflags(write=False)
    _LUT_CACHE["turbo"] = lut
    return lut


def inferno_lut() -> np.ndarray:
    """(256, 3) uint8 Inferno colormap (cached, read-only)."""
    cached = _LUT_CACHE.get("inferno")
    if cached is not None:
        return cached
    xp = np.linspace(0.0, 1.0, len(_INFERNO_STOPS))
    x = np.linspace(0.0, 1.0, 256)
    rgb = np.stack([np.interp(x, xp, _INFERNO_STOPS[:, ch]) for ch in range(3)], axis=1)
    lut = np.round(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    lut.setflags(write=False)
    _LUT_CACHE["inferno"] = lut
    return lut


def get_lut(colormap: str = "jet") -> np.ndarray:
    """Return a cached (256, 3) uint8 LUT for ``colormap`` ('jet' | 'turbo' | 'inferno')."""
    name = (colormap or "jet").strip().lower()
    if name == "jet":
        return jet_lut()
    if name == "turbo":
        return turbo_lut()
    if name == "inferno":
        return inferno_lut()
    raise ValueError(f"Unsupported colormap '{colormap}'. Choose from {SUPPORTED_COLORMAPS}.")


def window_bounds(volume: np.ndarray, pct: Tuple[float, float] = (25, 99)) -> Tuple[float, float]:
    """Calculate window bounds. Fallback to (min, max) or (lo, lo + 1) when flat / non-finite."""
    if volume.size == 0:
        return 0.0, 1.0
    finite = volume[np.isfinite(volume)]
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(finite, pct)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(finite.min()), float(finite.max())
    if not np.isfinite(lo) or not np.isfinite(hi):
        return 0.0, 1.0
    if hi <= lo:
        hi = float(lo) + 1.0
    return float(lo), float(hi)


def normalize_attention(attention: np.ndarray, mode: str = "mean", head: int = 0) -> np.ndarray:
    """(L, H, W, S) -> (H, W, S) float32 in [0, 1]."""
    amap = reduce_attention(attention, mode, head)
    lo, hi = amap.min(), amap.max()
    if hi > lo:
        return ((amap - lo) / (hi - lo)).astype(np.float32)
    return np.zeros(amap.shape, dtype=np.float32)


def contour_mask(seg2d: np.ndarray, width: int = 1) -> np.ndarray:
    """Boundary of a 2D binary mask using 4-neighbor erosion (pure numpy), optionally thickened to ``width`` px."""
    if width < 1:
        raise ValueError(f"contour width must be >= 1, got {width}")
    mask = seg2d > 0.5
    if not np.any(mask):
        return np.zeros(seg2d.shape, dtype=bool)
    # 4-neighbor erosion
    eroded = np.copy(mask)
    eroded[1:, :] &= mask[:-1, :]
    eroded[:-1, :] &= mask[1:, :]
    eroded[:, 1:] &= mask[:, :-1]
    eroded[:, :-1] &= mask[:, 1:]
    edge = mask & ~eroded
    for _ in range(int(width) - 1):
        dilated = np.copy(edge)
        dilated[1:, :] |= edge[:-1, :]
        dilated[:-1, :] |= edge[1:, :]
        dilated[:, 1:] |= edge[:, :-1]
        dilated[:, :-1] |= edge[:, 1:]
        edge = dilated
    return edge


def _validate_segmentation_shape(volume: np.ndarray, segmentation: Optional[np.ndarray]) -> None:
    if segmentation is not None and segmentation.shape != volume.shape:
        raise ValueError(
            f"segmentation shape {segmentation.shape} must match volume shape {volume.shape}"
        )


def compose_slice(
    volume: np.ndarray,
    attn_norm: np.ndarray,
    k: int,
    window: Tuple[float, float],
    *,
    segmentation: Optional[np.ndarray] = None,
    threshold: Tuple[int, int] = (40, 255),
    alpha: float = 0.5,
    colormap: str = "jet",
    contour: bool = True,
    contour_rgb: Tuple[int, int, int] = (255, 255, 0),
    contour_color: Optional[Tuple[int, int, int]] = None,
    contour_width: int = 1,
) -> np.ndarray:
    """Compose one axial slice as RGB uint8."""
    _validate_segmentation_shape(volume, segmentation)
    bg_slice = axial_view(volume, k)
    lo, hi = float(window[0]), float(window[1])
    if hi <= lo:
        base = np.zeros_like(bg_slice, dtype=np.float32)
    else:
        base = np.clip((bg_slice - lo) / (hi - lo), 0, 1).astype(np.float32)
    base_rgb = (np.stack([base] * 3, axis=-1) * 255).astype(np.float32)

    attn_slice = axial_view(attn_norm, k)
    thr0, thr1 = threshold[0] / 255.0, threshold[1] / 255.0
    t = np.clip((attn_slice - thr0) / (thr1 - thr0 + 1e-8), 0, 1)

    lut = get_lut(colormap)
    indices = np.clip((t * 255).round().astype(np.int32), 0, 255)
    colour_rgb = lut[indices].astype(np.float32)

    w = (t * alpha).reshape(t.shape + (1,))
    rgb = base_rgb * (1 - w) + colour_rgb * w
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    if contour and segmentation is not None:
        seg_slice = axial_view(segmentation, k)
        c_mask = contour_mask(seg_slice, width=contour_width)
        color = contour_color if contour_color is not None else contour_rgb
        rgb[c_mask] = color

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
    rendered_slices: Optional[List[np.ndarray]] = None,
    **kw,
) -> np.ndarray:
    """Tile all slices into a grid."""
    _validate_segmentation_shape(volume, segmentation)
    if rendered_slices is not None:
        source_slices = rendered_slices
    else:
        source_slices = [
            compose_slice(volume, attn_norm, k, window, segmentation=segmentation, **kw)
            for k in range(volume.shape[-1])
        ]

    if not source_slices:
        return np.zeros((10, 10, 3), dtype=np.uint8)

    slices: List[np.ndarray] = []
    for k, sl in enumerate(source_slices):
        if labels:
            img = Image.fromarray(sl)
            draw = ImageDraw.Draw(img)
            draw.text((2, 2), str(k), fill=(255, 255, 255))
            slices.append(np.array(img))
        else:
            slices.append(sl)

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
    head: int = 0,
    colormap: str = "jet",
    contour: bool = True,
    **kw,
) -> Dict[str, Union[Path, List[Path]]]:
    """Write grid and per-slice PNGs, rendering each slice once."""
    if volume is None or attention is None:
        raise ValueError("volume and attention must not be None")
    if attention.ndim != 4:
        raise ValueError(f"attention must be 4D (L,H,W,S), got {attention.ndim}D")
    if attention.shape[1:] != volume.shape:
        raise ValueError(f"attention spatial shape {attention.shape[1:]} must match volume {volume.shape}")
    _validate_segmentation_shape(volume, segmentation)

    out_dir = Path(out_dir)
    attn_dir = out_dir / "attention"
    attn_dir.mkdir(parents=True, exist_ok=True)

    attn_norm = normalize_attention(attention, mode=reduce, head=head)
    window = window_bounds(volume)

    grid_kwargs = {}
    for grid_key in ("cols", "pad", "labels"):
        if grid_key in kw:
            grid_kwargs[grid_key] = kw.pop(grid_key)

    rendered_slices = [
        compose_slice(
            volume,
            attn_norm,
            k,
            window,
            segmentation=segmentation,
            colormap=colormap,
            contour=contour,
            **kw,
        )
        for k in range(volume.shape[-1])
    ]

    # Grid (reuses pre-rendered slices)
    grid_arr = compose_grid(
        volume,
        attn_norm,
        window,
        segmentation=segmentation,
        rendered_slices=rendered_slices,
        **grid_kwargs,
    )
    grid_path = out_dir / "attention_grid.png"
    with tempfile.NamedTemporaryFile(suffix=".png", dir=str(out_dir), delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        Image.fromarray(grid_arr).save(tmp_path)
        os.replace(tmp_path, grid_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    # Slices (save already-rendered arrays)
    slice_paths: List[Path] = []
    for k, sl_arr in enumerate(rendered_slices):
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
