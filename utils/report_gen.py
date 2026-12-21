"""Clinical-style PDF report generation for the NPC detection pipeline.

Pure NumPy + Pillow + SimpleITK helpers are always importable without heavy ML
or plotting dependencies (no ``torch``, ``torchvision``, ``matplotlib``,
``imageio``, or ``cv2``). ReportLab PDF generation is guarded behind
``_HAS_REPORTLAB`` so helper unit tests run even when ``reportlab`` is absent.
"""

from __future__ import annotations

import collections
import datetime
import html
import importlib.resources
import io
import logging
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import SimpleITK as sitk
from PIL import Image as PILImage
from PIL import ImageDraw

try:
    from attention_render import (
        axial_view,
        contour_mask,
        jet_lut,
        normalize_attention,
        window_bounds,
    )
except ImportError:
    def axial_view(vol3d: np.ndarray, k: int) -> np.ndarray:
        """Axial slice ``k`` of an (H, W, S) RAS+ array, anterior up and patient-right left."""
        return np.ascontiguousarray(vol3d[:, :, k].T[::-1, ::-1])

    def jet_lut() -> np.ndarray:
        """(256, 3) uint8 JET colormap lookup table."""
        x = np.linspace(0, 1, 256)
        r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
        g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
        b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
        return (np.stack([r, g, b], axis=1) * 255).astype(np.uint8)

    def window_bounds(volume: np.ndarray, pct: Tuple[float, float] = (25, 99)) -> Tuple[float, float]:
        """Calculate robust intensity window bounds with fallback for flat arrays."""
        if volume.size == 0:
            return 0.0, 1.0
        vol = np.asarray(volume, dtype=np.float32)
        lo, hi = np.percentile(vol, pct)
        if hi <= lo:
            lo, hi = float(vol.min()), float(vol.max())
        if hi <= lo:
            hi = lo + 1.0
        return float(lo), float(hi)

    def normalize_attention(attention: np.ndarray, mode: str = "mean", head: int = 0) -> np.ndarray:
        """Reduce ``(L, H, W, S)`` attention and min-max normalize to ``[0, 1]`` float32."""
        arr = np.asarray(attention, dtype=np.float32)
        if mode == "mean":
            amap = arr.mean(axis=0, dtype=np.float32)
        elif mode == "max":
            amap = arr.max(axis=0).astype(np.float32)
        elif mode == "head":
            amap = arr[head].astype(np.float32)
        else:
            raise ValueError(f"Unknown reduce mode: {mode}")
        lo, hi = float(amap.min()), float(amap.max())
        if hi > lo:
            return ((amap - lo) / (hi - lo)).astype(np.float32)
        return np.zeros(amap.shape, dtype=np.float32)

    def contour_mask(seg2d: np.ndarray) -> np.ndarray:
        """Boundary of a 2D binary mask using 4-neighbor erosion."""
        mask = np.asarray(seg2d) > 0.5
        if not np.any(mask):
            return np.zeros(mask.shape, dtype=bool)
        eroded = np.copy(mask)
        eroded[1:, :] &= mask[:-1, :]
        eroded[:-1, :] &= mask[1:, :]
        eroded[:, 1:] &= mask[:, :-1]
        eroded[:, :-1] &= mask[:, 1:]
        return mask & ~eroded


try:
    from reportlab.lib.colors import Color, HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.platypus import (
        Flowable,
        Frame,
        Image,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        TopPadder,
    )

    _HAS_REPORTLAB = True
except ImportError:
    _HAS_REPORTLAB = False


logger = logging.getLogger("ReportGen")

HERE = Path(__file__).resolve().parent
FALLBACK_ASSET_ROOT = HERE.parent / "ui" / "assets"

RUO_DISCLAIMER = (
    "Research use only; not a clinical medical device. AI scores and attention maps "
    "support, and do not replace, qualified radiologist review."
)

DEFAULT_INSTITUTION = "The Chinese University of Hong Kong"
DEFAULT_DEPARTMENT = "Department of Imaging and Interventional Radiology"
DECISION_THRESHOLD = 0.5

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

_FONT_CANDIDATES = (
    # Liberation Serif (Linux standard)
    (
        "ReportSerif",
        (
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
            "/usr/share/fonts/liberation/LiberationSerif-Regular.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
        ),
        (
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
            "/usr/share/fonts/liberation/LiberationSerif-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf",
        ),
        (
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
            "/usr/share/fonts/liberation/LiberationSerif-Italic.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSerif-Italic.ttf",
        ),
    ),
    # DejaVu Serif (Linux / macOS / Windows)
    (
        "ReportSerif",
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "/usr/share/fonts/dejavu/DejaVuSerif.ttf",
            "/Library/Fonts/DejaVuSerif.ttf",
            "~/Library/Fonts/DejaVuSerif.ttf",
            "C:\\Windows\\Fonts\\DejaVuSerif.ttf",
        ),
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/dejavu/DejaVuSerif-Bold.ttf",
            "/Library/Fonts/DejaVuSerif-Bold.ttf",
            "~/Library/Fonts/DejaVuSerif-Bold.ttf",
            "C:\\Windows\\Fonts\\DejaVuSerif-Bold.ttf",
        ),
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
            "/usr/share/fonts/dejavu/DejaVuSerif-Italic.ttf",
            "/Library/Fonts/DejaVuSerif-Italic.ttf",
            "~/Library/Fonts/DejaVuSerif-Italic.ttf",
            "C:\\Windows\\Fonts\\DejaVuSerif-Italic.ttf",
        ),
    ),
)

_UNICODE_TO_ASCII = (
    ("\u2192", "->"),   # right arrow
    ("\u00b3", "3"),    # superscript 3 (cm3)
    ("\u2014", "--"),   # em dash
    ("\u2013", "-"),    # en dash
)


def inch_to_pt(inch: float, dpi: float = 72.0) -> float:
    return dpi * inch


def pt_to_inch(pt: float, dpi: float = 72.0) -> float:
    return pt / dpi


def safe_text(text: Any, unicode_capable: bool = False) -> str:
    """Convert text to ASCII-safe equivalents when TrueType Unicode fonts are unavailable."""
    s = "" if text is None else str(text)
    if unicode_capable:
        return s
    for src, dst in _UNICODE_TO_ASCII:
        s = s.replace(src, dst)
    return s


def _first_existing_path(candidates: Sequence[str]) -> Optional[Path]:
    for raw in candidates:
        p = Path(os.path.expanduser(raw))
        if p.is_file():
            return p
    return None


def resolve_fonts() -> Dict[str, Any]:
    """Resolve cross-platform font paths and Base-14 fallbacks without failing."""
    for family, reg_cands, bold_cands, italic_cands in _FONT_CANDIDATES:
        reg_path = _first_existing_path(reg_cands)
        bold_path = _first_existing_path(bold_cands)
        italic_path = _first_existing_path(italic_cands)
        if reg_path and bold_path and italic_path:
            return {
                "serif": family,
                "serif_bold": f"{family}-Bold",
                "serif_italic": f"{family}-Italic",
                "sans": "Helvetica",
                "sans_bold": "Helvetica-Bold",
                "mono": "Courier",
                "mono_bold": "Courier-Bold",
                "unicode_capable": True,
                "ttf_paths": {
                    family: str(reg_path),
                    f"{family}-Bold": str(bold_path),
                    f"{family}-Italic": str(italic_path),
                },
            }

    return {
        "serif": "Times-Roman",
        "serif_bold": "Times-Bold",
        "serif_italic": "Times-Italic",
        "sans": "Helvetica",
        "sans_bold": "Helvetica-Bold",
        "mono": "Courier",
        "mono_bold": "Courier-Bold",
        "unicode_capable": False,
        "ttf_paths": {},
    }


def register_fonts() -> Dict[str, Any]:
    """Register resolved TrueType fonts with ReportLab if available; fall back to Base-14."""
    info = resolve_fonts()
    if not _HAS_REPORTLAB or not info["ttf_paths"]:
        return info

    try:
        for font_name, font_path in info["ttf_paths"].items():
            if font_name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(font_name, font_path))
        pdfmetrics.registerFontFamily(
            info["serif"],
            normal=info["serif"],
            bold=info["serif_bold"],
            italic=info["serif_italic"],
            boldItalic=info["serif_bold"],
        )
        return info
    except Exception as exc:
        logger.warning("Failed to register TrueType fonts, using PDF Base-14 fallback: %s", exc)
        return {
            "serif": "Times-Roman",
            "serif_bold": "Times-Bold",
            "serif_italic": "Times-Italic",
            "sans": "Helvetica",
            "sans_bold": "Helvetica-Bold",
            "mono": "Courier",
            "mono_bold": "Courier-Bold",
            "unicode_capable": False,
            "ttf_paths": {},
        }


_FONT_INFO = register_fonts()


def resolve_logo_bytes(logo_path: Optional[Union[str, Path]] = None) -> Optional[bytes]:
    """Load logo bytes from explicit path, env var, packaged ``utils/assets``, or fallback."""
    candidate = logo_path
    if candidate is None and "NPC_REPORT_LOGO" in os.environ:
        env_logo = os.environ["NPC_REPORT_LOGO"].strip()
        if not env_logo or env_logo.lower() == "none":
            return None
        candidate = env_logo

    if candidate is not None:
        raw = str(candidate).strip()
        if not raw or raw.lower() == "none":
            return None
        p = Path(raw)
        if p.is_file():
            return p.read_bytes()
        logger.warning("Configured NPC report logo not found at %s; skipping logo.", p)
        return None

    try:
        pkg_logo = importlib.resources.files("utils") / "assets" / "Logo.jpg"
        if pkg_logo.is_file():
            return pkg_logo.read_bytes()
    except Exception:
        pass

    for fallback in (HERE / "assets" / "Logo.jpg", FALLBACK_ASSET_ROOT / "Logo.jpg"):
        if fallback.is_file():
            return fallback.read_bytes()
    return None


def resolve_branding(
    institution: Optional[str] = None,
    department: Optional[str] = None,
    logo_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Resolve configurable institution/department branding and optional logo bytes."""
    inst = institution if institution is not None else os.environ.get("NPC_REPORT_INSTITUTION", DEFAULT_INSTITUTION)
    dept = department if department is not None else os.environ.get("NPC_REPORT_DEPARTMENT", DEFAULT_DEPARTMENT)
    return {
        "institution": str(inst),
        "department": str(dept),
        "logo_bytes": resolve_logo_bytes(logo_path=logo_path),
    }


# ---------------------------------------------------------------------------
# Geometry, image processing, and grid rendering (pure NumPy + Pillow + SITK)
# ---------------------------------------------------------------------------

def images_geometrically_aligned(
    img_a: sitk.Image,
    img_b: sitk.Image,
    atol: float = 1e-4,
) -> bool:
    """Return True if two 3D SimpleITK images share size, spacing, origin, and direction."""
    if img_a.GetSize() != img_b.GetSize():
        return False
    if not np.allclose(img_a.GetSpacing(), img_b.GetSpacing(), rtol=1e-4, atol=atol):
        return False
    if not np.allclose(img_a.GetOrigin(), img_b.GetOrigin(), rtol=1e-4, atol=atol):
        return False
    if not np.allclose(img_a.GetDirection(), img_b.GetDirection(), rtol=1e-4, atol=atol):
        return False
    return True


def align_segmentation_to_image(image: sitk.Image, segmentation: sitk.Image) -> sitk.Image:
    """Resample ``segmentation`` onto ``image`` with nearest-neighbor if grids differ."""
    if images_geometrically_aligned(image, segmentation):
        return segmentation
    return sitk.Resample(
        segmentation,
        image,
        sitk.Transform(3, sitk.sitkIdentity),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )


def compute_lesion_volume_cm3(segmentation: Optional[sitk.Image]) -> float:
    """Compute physical lesion volume (cm^3) from the original segmentation image."""
    if segmentation is None:
        return 0.0
    binary = sitk.Cast(segmentation > 0, sitk.sitkUInt8)
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(binary)
    if 1 not in stats.GetLabels():
        return 0.0
    return float(stats.GetPhysicalSize(1)) / 1000.0


def extract_display_image(res: Any) -> Optional[sitk.Image]:
    """Return ``res.normalized_image``, or build a SimpleITK image from ``res.volume``."""
    norm_img = getattr(res, "normalized_image", None)
    if norm_img is not None:
        return norm_img
    vol = getattr(res, "volume", None)
    if vol is not None:
        arr = np.asarray(vol, dtype=np.float32)
        if arr.ndim == 3 and arr.size > 0:
            # InferenceResult.volume is (H, W, S); SimpleITK GetImageFromArray expects (S, W, H).
            return sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(arr, (2, 1, 0))))
    return None


def make_placeholder_image(
    message: str = "MRI preview unavailable",
    width: int = 480,
    height: int = 160,
) -> np.ndarray:
    """Render a clean RGB uint8 placeholder image using Pillow."""
    img = PILImage.new("RGB", (width, height), color=(28, 36, 48))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(4, 4), (width - 5, height - 5)], outline=(95, 112, 138), width=1)
    bbox = draw.textbbox((0, 0), message)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((width - tw) // 2, (height - th) // 2), message, fill=(226, 232, 240))
    return np.asarray(img, dtype=np.uint8)


def _window_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Cast array to float32 and robustly window to uint8 [0, 255]."""
    farr = np.asarray(arr, dtype=np.float32)
    if farr.size == 0:
        return np.zeros(farr.shape, dtype=np.uint8)
    lo, hi = np.percentile(farr, (1.0, 99.0))
    if hi <= lo:
        lo, hi = float(farr.min()), float(farr.max())
    if hi <= lo:
        return np.zeros(farr.shape, dtype=np.uint8)
    scaled = np.clip((farr - lo) / (hi - lo), 0.0, 1.0) * 255.0
    return scaled.astype(np.uint8)


def _to_nhwc_rgb(slices: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Normalize input slice batch into ``(N, H, W, 3)`` uint8."""
    arr = np.asarray(slices)
    if arr.ndim == 2:
        arr = arr[None, ..., None]
    elif arr.ndim == 3:
        arr = arr[..., None]
    elif arr.ndim == 4:
        # Handle (N, C, H, W) when C in (1, 3) and trailing dims are spatial.
        if arr.shape[1] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (0, 2, 3, 1))
    else:
        raise ValueError(f"Expected 2D-4D slice array, got shape {arr.shape}")

    if normalize:
        arr = _window_to_uint8(arr)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] > 3:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr)


def make_grid_np(
    slices: np.ndarray,
    nrow: int = 3,
    padding: int = 2,
    normalize: bool = True,
    pad_value: int = 0,
) -> np.ndarray:
    """Tile a stack of 2D/RGB slices into an ``(H_grid, W_grid, 3)`` uint8 grid."""
    batch = _to_nhwc_rgb(slices, normalize=normalize)
    n, h, w, _ = batch.shape
    if n == 0:
        return make_placeholder_image("No slices available")
    nrow = max(1, min(int(nrow), n))
    ncols = nrow
    nrows = math.ceil(n / ncols)
    pad = max(0, int(padding))

    grid_h = nrows * h + (nrows + 1) * pad
    grid_w = ncols * w + (ncols + 1) * pad
    grid = np.full((grid_h, grid_w, 3), int(np.clip(pad_value, 0, 255)), dtype=np.uint8)

    for idx in range(n):
        r, c = divmod(idx, ncols)
        y = pad + r * (h + pad)
        x = pad + c * (w + pad)
        grid[y : y + h, x : x + w] = batch[idx]
    return grid


def _dilate_mask(mask: np.ndarray, iterations: int) -> np.ndarray:
    """4-neighbor binary dilation in pure NumPy."""
    out = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(0, int(iterations))):
        nxt = out.copy()
        nxt[1:, :] |= out[:-1, :]
        nxt[:-1, :] |= out[1:, :]
        nxt[:, 1:] |= out[:, :-1]
        nxt[:, :-1] |= out[:, 1:]
        out = nxt
    return out


def draw_grid_contour(
    im_grid: np.ndarray,
    seg: Sequence[Optional[np.ndarray]],
    crop: Optional[Dict[str, Sequence[int]]] = None,
    nrow: Optional[int] = None,
    offset: int = 0,
    background: int = 0,
    margins: int = 1,
    color: Optional[Sequence[Tuple[int, int, int]]] = None,
    thickness: int = 2,
    alpha: float = 0.5,
    **kwargs: Any,
) -> np.ndarray:
    """Render an image grid with pure-NumPy segmentation contours overlaid."""
    assert (offset is None) or (offset >= 0), "Incorrect offset setting!"
    im_arr = np.asarray(im_grid, dtype=np.float32)
    if im_arr.ndim == 4 and im_arr.shape[1] in (1, 3) and im_arr.shape[-1] not in (1, 3):
        im_arr = np.transpose(im_arr, (0, 2, 3, 1))
    if im_arr.ndim == 4 and im_arr.shape[-1] == 1:
        im_arr = im_arr[..., 0]

    h_dim, w_dim = im_arr.shape[1], im_arr.shape[2]
    lower_bound = [0, 0]
    upper_bound = [h_dim, w_dim]
    if crop is not None:
        center = crop["center"]
        size = crop["size"]
        lower_bound = [
            max(0, min(dim - 1, int(c - s // 2)))
            for c, s, dim in zip(center, size, (h_dim, w_dim))
        ]
        upper_bound = [
            max(lb + 1, min(lb + max(1, int(s)), dim))
            for lb, s, dim in zip(lower_bound, size, (h_dim, w_dim))
        ]
        im_arr = im_arr[:, lower_bound[0] : upper_bound[0], lower_bound[1] : upper_bound[1]]

    n_slices = im_arr.shape[0]
    if nrow is None:
        nrow = max(1, int(math.ceil(math.sqrt(max(1, n_slices)))))

    rgb_slices = _to_nhwc_rgb(im_arr, normalize=True).astype(np.float32)
    colors = list(color) if color else [(255, 100, 55)]

    for idx, ss in enumerate(seg or ()):
        if ss is None:
            continue
        ss_arr = np.asarray(ss, dtype=np.float32)
        if ss_arr.ndim == 4 and ss_arr.shape[1] == 1:
            ss_arr = ss_arr[:, 0]
        if offset:
            ss_arr = np.pad(ss_arr, [(offset, 0), (0, 0), (0, 0)], constant_values=0)
        if crop is not None:
            ss_arr = ss_arr[:, lower_bound[0] : upper_bound[0], lower_bound[1] : upper_bound[1]]

        col = np.asarray(colors[idx % len(colors)], dtype=np.float32)
        limit = min(n_slices, ss_arr.shape[0])
        for z in range(limit):
            cmask = contour_mask(ss_arr[z] > 0.5)
            if thickness > 1 and np.any(cmask):
                cmask = _dilate_mask(cmask, thickness - 1)
            if np.any(cmask):
                rgb_slices[z, cmask] = rgb_slices[z, cmask] * (1.0 - alpha) + col * alpha

    return make_grid_np(
        np.clip(rgb_slices, 0, 255).astype(np.uint8),
        nrow=nrow,
        padding=margins,
        normalize=False,
        pad_value=background,
    )


def make_attention_grid(
    volume: np.ndarray,
    attention: np.ndarray,
    ncol: int = 6,
    alpha: float = 0.5,
    pad: int = 2,
) -> np.ndarray:
    """Tile all axial slices with a JET self-attention overlay (pure NumPy + Pillow)."""
    vol = np.asarray(volume, dtype=np.float32)
    if vol.ndim != 3 or vol.shape[-1] == 0:
        return make_placeholder_image("Attention map unavailable")

    amap = normalize_attention(np.asarray(attention, dtype=np.float32), mode="mean")
    lut = jet_lut()

    n = vol.shape[-1]
    ncol = max(1, min(int(ncol), n))
    tiles: List[np.ndarray] = []

    for k in range(n):
        bg = axial_view(vol, k).astype(np.float32)
        lo_k, hi_k = np.percentile(bg, (1.0, 99.0))
        if hi_k <= lo_k:
            lo_k, hi_k = float(bg.min()), float(bg.max())
        if hi_k <= lo_k:
            base = np.zeros(bg.shape, dtype=np.uint8)
        else:
            base = np.clip((bg - lo_k) / (hi_k - lo_k) * 255.0, 0, 255).astype(np.uint8)
        rgb = np.repeat(base[..., None], 3, axis=2).astype(np.float32)

        t = axial_view(amap, k)
        colour = lut[np.round(np.clip(t, 0.0, 1.0) * 255.0).astype(np.uint8)].astype(np.float32)
        w = (np.clip(t, 0.0, 1.0) * alpha)[..., None]
        blended = np.clip(rgb * (1.0 - w) + colour * w, 0, 255).astype(np.uint8)

        pil_tile = PILImage.fromarray(blended)
        draw = ImageDraw.Draw(pil_tile)
        label = str(k)
        draw.text((5, 3), label, fill=(0, 0, 0))
        draw.text((4, 2), label, fill=(255, 255, 255))
        tiles.append(np.pad(np.asarray(pil_tile, dtype=np.uint8), ((pad, pad), (pad, pad), (0, 0))))

    rows = math.ceil(n / ncol)
    tiles += [np.zeros_like(tiles[0])] * (rows * ncol - n)
    return np.concatenate(
        [np.concatenate(tiles[r * ncol : (r + 1) * ncol], axis=1) for r in range(rows)],
        axis=0,
    )


def _largest_connected_component_3d_numpy(mask: np.ndarray) -> np.ndarray:
    """Return a boolean mask of the largest 6-connected 3D component (pure NumPy BFS)."""
    fg = np.asarray(mask, dtype=bool)
    if not np.any(fg):
        return np.zeros(fg.shape, dtype=bool)

    shape = fg.shape
    visited = np.zeros(shape, dtype=bool)
    best_coords: List[Tuple[int, int, int]] = []
    neighbors = (
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    )

    xs, ys, zs = np.nonzero(fg)
    sx, sy, sz = shape
    for x0, y0, z0 in zip(xs.tolist(), ys.tolist(), zs.tolist()):
        if visited[x0, y0, z0]:
            continue
        visited[x0, y0, z0] = True
        queue: collections.deque[Tuple[int, int, int]] = collections.deque([(x0, y0, z0)])
        comp: List[Tuple[int, int, int]] = []
        while queue:
            cx, cy, cz = queue.popleft()
            comp.append((cx, cy, cz))
            for dx, dy, dz in neighbors:
                nx, ny, nz = cx + dx, cy + dy, cz + dz
                if 0 <= nx < sx and 0 <= ny < sy and 0 <= nz < sz:
                    if fg[nx, ny, nz] and not visited[nx, ny, nz]:
                        visited[nx, ny, nz] = True
                        queue.append((nx, ny, nz))
        if len(comp) > len(best_coords):
            best_coords = comp

    out = np.zeros(shape, dtype=bool)
    if best_coords:
        idx = np.asarray(best_coords, dtype=np.intp)
        out[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return out


def _largest_connected_component_3d(mask: np.ndarray, *, use_sitk: bool = True) -> np.ndarray:
    """Extract the largest 6-connected 3D component from a binary mask.

    Uses SimpleITK when ``use_sitk=True`` and SimpleITK is available, with a
    deterministic pure-NumPy 3D BFS fallback.
    """
    fg = np.asarray(mask, dtype=bool)
    if fg.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape {fg.shape}")
    if not np.any(fg):
        return np.zeros(fg.shape, dtype=bool)

    if use_sitk:
        try:
            # SimpleITK ConnectedComponent preserves voxel connectivity regardless of axis order.
            seg_img = sitk.GetImageFromArray(np.ascontiguousarray(fg.astype(np.uint8)))
            cc_img = sitk.ConnectedComponent(seg_img, False)
            stats = sitk.LabelShapeStatisticsImageFilter()
            stats.Execute(cc_img)
            labels = list(stats.GetLabels())
            if not labels:
                return np.zeros(fg.shape, dtype=bool)
            best_label = max(labels, key=lambda lbl: (int(stats.GetNumberOfPixels(lbl)), -int(lbl)))
            cc_arr = sitk.GetArrayFromImage(cc_img)
            return cc_arr == best_label
        except Exception as exc:
            logger.debug("SimpleITK connected-component failed, using NumPy BFS fallback: %s", exc)

    return _largest_connected_component_3d_numpy(fg)


def select_top_attention_slices(
    attention: np.ndarray,
    segmentation: Optional[np.ndarray] = None,
    n: int = 3,
    reduce: str = "mean",
) -> Tuple[List[int], Dict[str, Any]]:
    """Select the top-``n`` highest-attention slice indices in ascending spatial order.

    Args:
        attention: Attention array of shape ``(L, H, W, S)`` or ``(H, W, S)``.
        segmentation: Optional 3D segmentation mask of shape ``(H, W, S)``.
            When non-empty, only slices intersecting the largest 3D connected
            component (primary tumour) are ranked, by mean attention inside the
            primary tumour mask on each slice (tie-break: max attention, index).
            When absent or empty, all slices are ranked by peak (max) attention
            across the full slice (tie-break: mean attention, index).
        n: Maximum number of slice indices to return.
        reduce: Layer reduction mode when ``attention`` is 4D (``"mean"`` or ``"max"``).

    Returns:
        ``(selected_indices, metadata)`` where ``selected_indices`` is sorted
        ascending in slice index order.
    """
    attn_arr = np.nan_to_num(np.asarray(attention, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if attn_arr.ndim == 4:
        if reduce == "mean":
            attn_3d = attn_arr.mean(axis=0, dtype=np.float32)
        elif reduce == "max":
            attn_3d = attn_arr.max(axis=0).astype(np.float32)
        else:
            raise ValueError(f"Unknown reduce mode '{reduce}'. Choose from ('mean', 'max').")
    elif attn_arr.ndim == 3:
        attn_3d = attn_arr
    else:
        raise ValueError(f"Expected 3D (H,W,S) or 4D (L,H,W,S) attention, got shape {attn_arr.shape}")

    n_total = int(attn_3d.shape[-1])
    if n_total == 0 or n <= 0:
        has_seg = segmentation is not None and bool(np.any(np.asarray(segmentation) > 0))
        return [], {
            "mode": "primary_tumour_attention" if has_seg else "global_attention",
            "n_seg_slices": 0,
            "n_primary_slices": 0,
            "n_total_slices": n_total,
            "primary_mask": None,
            "scores": {},
        }

    if segmentation is not None:
        seg_arr = np.asarray(segmentation)
        if seg_arr.shape != attn_3d.shape:
            raise ValueError(
                f"segmentation shape {seg_arr.shape} must match attention spatial shape {attn_3d.shape}"
            )
        seg_bool = seg_arr > 0
        n_seg_slices = int(np.count_nonzero(seg_bool.any(axis=(0, 1))))
        if n_seg_slices > 0:
            primary_mask = _largest_connected_component_3d(seg_bool)
            candidates = [k for k in range(n_total) if bool(primary_mask[:, :, k].any())]
            scores: Dict[int, Dict[str, float]] = {}
            ranked_items: List[Tuple[float, float, int]] = []
            for k in candidates:
                vals = attn_3d[:, :, k][primary_mask[:, :, k]]
                mean_score = float(vals.mean())
                max_score = float(vals.max())
                scores[k] = {"mean": mean_score, "max": max_score}
                ranked_items.append((-mean_score, -max_score, k))
            ranked_items.sort()
            selected = sorted(item[2] for item in ranked_items[: min(int(n), len(ranked_items))])
            return selected, {
                "mode": "primary_tumour_attention",
                "n_seg_slices": n_seg_slices,
                "n_primary_slices": len(candidates),
                "n_total_slices": n_total,
                "primary_mask": primary_mask,
                "scores": scores,
            }

    scores = {}
    ranked_global: List[Tuple[float, float, int]] = []
    for k in range(n_total):
        sl = attn_3d[:, :, k]
        max_score = float(sl.max())
        mean_score = float(sl.mean())
        scores[k] = {"mean": mean_score, "max": max_score}
        ranked_global.append((-max_score, -mean_score, k))
    ranked_global.sort()
    selected = sorted(item[2] for item in ranked_global[: min(int(n), n_total)])
    return selected, {
        "mode": "global_attention",
        "n_seg_slices": 0,
        "n_primary_slices": 0,
        "n_total_slices": n_total,
        "primary_mask": None,
        "scores": scores,
    }


def draw_attention_selected_grid(
    volume: np.ndarray,
    attention: np.ndarray,
    segmentation: Optional[np.ndarray] = None,
    *,
    n: int = 3,
    reduce: str = "mean",
    image_setting: Optional[Dict[str, int]] = None,
    contour_color: Tuple[int, int, int] = (255, 100, 55),
    contour_alpha: float = 0.8,
    contour_thickness: int = 1,
    margins: int = 2,
    draw_labels: bool = True,
) -> Tuple[np.ndarray, List[int], Dict[str, Any]]:
    """Render the top-``n`` highest-attention axial slices in canonical orientation.

    Uses ``axial_view`` (``vol[:, :, k].T[::-1, ::-1]``) and case-wide
    ``(25, 99)`` percentile windowing so Page 1 aligns directly with Page 2.
    """
    cfg = {"max_slice_size": 400, "padding_size": 150, "nrow": 3, "n": 3}
    if image_setting:
        cfg.update(image_setting)

    vol = np.asarray(volume, dtype=np.float32)
    selected_indices, meta = select_top_attention_slices(
        attention,
        segmentation=segmentation,
        n=n,
        reduce=reduce,
    )
    if vol.ndim != 3 or vol.shape[-1] == 0 or not selected_indices:
        return make_placeholder_image("No slices available"), selected_indices, meta

    lo, hi = window_bounds(vol, pct=(25, 99))
    denom = float(hi - lo) if hi > lo else 1.0
    primary_mask: Optional[np.ndarray] = meta.get("primary_mask")

    sample_view = axial_view(vol, selected_indices[0])
    view_h, view_w = sample_view.shape[:2]
    y0, y1, x0, x1 = 0, view_h, 0, view_w

    if primary_mask is not None and np.any(primary_mask):
        union_view = np.ascontiguousarray(primary_mask.any(axis=2).T[::-1, ::-1])
        ys, xs = np.nonzero(union_view)
        if ys.size > 0:
            h_box = int(ys.max() - ys.min()) + 1
            w_box = int(xs.max() - xs.min()) + 1
            weight_view = np.ascontiguousarray(primary_mask.sum(axis=2).T[::-1, ::-1])
            wy, wx = np.nonzero(weight_view)
            weights = weight_view[wy, wx].astype(np.float64)
            cy = float((wy * weights).sum() / weights.sum())
            cx = float((wx * weights).sum() / weights.sum())

            side = min(int(cfg["max_slice_size"]), max(h_box, w_box) + int(cfg["padding_size"]))
            crop_h = max(1, min(side, view_h))
            crop_w = max(1, min(side, view_w))
            y0 = max(0, min(view_h - crop_h, int(round(cy - crop_h / 2.0))))
            x0 = max(0, min(view_w - crop_w, int(round(cx - crop_w / 2.0))))
            y1 = y0 + crop_h
            x1 = x0 + crop_w

    col = np.asarray(contour_color, dtype=np.float32)
    tiles: List[np.ndarray] = []
    for k in selected_indices:
        bg = axial_view(vol, k).astype(np.float32)
        bg = np.nan_to_num(bg, nan=lo, posinf=hi, neginf=lo)
        base = np.clip((bg - lo) / denom * 255.0, 0.0, 255.0).astype(np.uint8)
        tile_gray = base[y0:y1, x0:x1]
        rgb = np.repeat(tile_gray[..., None], 3, axis=2).astype(np.float32)

        if primary_mask is not None:
            seg_crop = axial_view(primary_mask, k)[y0:y1, x0:x1]
            cmask = contour_mask(seg_crop)
            if contour_thickness > 1 and np.any(cmask):
                cmask = _dilate_mask(cmask, contour_thickness - 1)
            if np.any(cmask):
                rgb[cmask] = rgb[cmask] * (1.0 - contour_alpha) + col * contour_alpha

        tile_u8 = np.clip(rgb, 0, 255).astype(np.uint8)
        if draw_labels:
            pil_tile = PILImage.fromarray(tile_u8)
            draw = ImageDraw.Draw(pil_tile)
            label = f"#{k}"
            draw.text((5, 3), label, fill=(0, 0, 0))
            draw.text((4, 2), label, fill=(255, 255, 255))
            tile_u8 = np.asarray(pil_tile, dtype=np.uint8)
        tiles.append(tile_u8)

    target_n = max(1, int(n))
    if len(tiles) < target_n:
        tile_shape = tiles[0].shape
        tiles.extend(np.zeros(tile_shape, dtype=np.uint8) for _ in range(target_n - len(tiles)))

    grid = make_grid_np(
        np.stack(tiles, axis=0),
        nrow=target_n,
        padding=margins,
        normalize=False,
        pad_value=0,
    )
    return grid, selected_indices, meta


def draw_image_grid(
    img: Optional[Union[sitk.Image, str, Path]],
    seg: Optional[Union[sitk.Image, str, Path]] = None,
    mode: Optional[int] = None,
    return_num_seg: bool = False,
    image_setting: Optional[Dict[str, int]] = None,
    is_suspicious: bool = True,
) -> Union[np.ndarray, Tuple[np.ndarray, Tuple[int, int]]]:
    """Generate a tiled axial MRI summary grid (with optional contour overlay)."""
    cfg = {"max_slice_size": 400, "padding_size": 150, "nrow": 3, "n": 3}
    if image_setting:
        cfg.update(image_setting)

    if img is None:
        placeholder = make_placeholder_image("MRI preview unavailable")
        return (placeholder, (0, 0)) if return_num_seg else placeholder

    if isinstance(img, (str, Path)):
        img = sitk.ReadImage(str(img))
    if seg is not None and isinstance(seg, (str, Path)):
        seg = sitk.ReadImage(str(seg))

    if seg is not None:
        seg = align_segmentation_to_image(img, seg)

    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    if arr.ndim != 3 or arr.shape[0] == 0:
        placeholder = make_placeholder_image("MRI preview unavailable")
        return (placeholder, (0, 0)) if return_num_seg else placeholder

    if mode is None:
        mode = 1 if (is_suspicious and seg is not None) else 0

    def _mode0(n_seg_count: int = 0) -> Union[np.ndarray, Tuple[np.ndarray, Tuple[int, int]]]:
        n = min(cfg["n"], arr.shape[0])
        mid = arr.shape[0] // 2
        start = max(0, mid - n // 2)
        end = min(arr.shape[0], start + n)
        if end - start < n and start > 0:
            start = max(0, end - n)
        grid = make_grid_np(arr[start:end], nrow=cfg["nrow"], padding=2, normalize=True)
        return (grid, (n_seg_count, int(arr.shape[0]))) if return_num_seg else grid

    if mode == 0 or seg is None:
        return _mode0(0)

    s_arr = (sitk.GetArrayFromImage(seg) > 0).astype(np.uint8)
    counts = np.sum(s_arr, axis=(1, 2), dtype=np.int64)
    non_zero = np.nonzero(counts)[0]

    if mode == 1:
        if len(non_zero) == 0:
            return _mode0(0)

        n = cfg["n"]
        ranked = non_zero[np.argsort(-counts[non_zero])]
        idx = np.sort(ranked[:n])

        seg_bin = sitk.Cast(seg > 0, sitk.sitkUInt8)
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(seg_bin)
        if 1 not in stats.GetLabels():
            return _mode0(0)

        cent = seg_bin.TransformPhysicalPointToIndex(stats.GetCentroid(1))
        bbox = stats.GetBoundingBox(1)
        side = min(cfg["max_slice_size"], max(bbox[3], bbox[4]) + cfg["padding_size"])
        crop = {"center": [cent[1], cent[0]], "size": [side, side]}

        img_sub = arr[idx]
        seg_sub = s_arr[idx].astype(np.float32)
        if len(idx) < n:
            pad_shape = (n - len(idx),) + tuple(arr.shape[1:])
            img_sub = np.concatenate([img_sub, np.zeros(pad_shape, dtype=np.float32)], axis=0)
            seg_sub = np.concatenate([seg_sub, np.zeros(pad_shape, dtype=np.float32)], axis=0)

        grid = draw_grid_contour(
            img_sub,
            [seg_sub],
            crop=crop,
            color=[(255, 100, 55)],
            nrow=cfg["nrow"],
            margins=2,
            thickness=1,
            alpha=0.8,
        )
        return (grid, (int(len(non_zero)), int(arr.shape[0]))) if return_num_seg else grid

    # Mode 2 (lesion-bounded stack) or Mode 3 (Huang tissue-bounded stack)
    stats = sitk.LabelShapeStatisticsImageFilter()
    use_seg_overlay = False
    if mode == 2 and len(non_zero) > 0:
        seg_bin = sitk.Cast(seg > 0, sitk.sitkUInt8)
        stats.Execute(seg_bin)
        if 1 in stats.GetLabels():
            ref = seg_bin
            use_seg_overlay = True
        else:
            mode = 3
    elif mode == 2:
        mode = 3

    if mode == 3:
        img_f32 = sitk.Cast(img, sitk.sitkFloat32)
        mask = None
        for thres in (
            lambda im: sitk.HuangThreshold(im, 0, 1, 200),
            lambda im: sitk.HuangThreshold(im, 0, 1, 128),
            lambda im: sitk.HuangThreshold(im * 50.0, 0, 1, 64),
        ):
            try:
                candidate = thres(img_f32)
                stats.Execute(candidate != 0)
                if 1 in stats.GetLabels():
                    mask = candidate
                    break
            except RuntimeError:
                continue
        if mask is None or 1 not in stats.GetLabels():
            return _mode0(int(len(non_zero)))
        ref = img_f32

    bbox = stats.GetBoundingBox(1)
    cent = ref.TransformPhysicalPointToIndex(stats.GetCentroid(1))
    w, h = bbox[3], bbox[4]
    z_total = arr.shape[0]

    disp_d = max(bbox[2] - 1, 0)
    disp_u = min(bbox[2] + bbox[5] + 1, z_total)
    disp_u = max(disp_u, min(disp_d + 1, z_total))
    if (disp_u - disp_d) > 20:
        diff = (disp_u - disp_d) - 20
        disp_d += diff // 2
        disp_u -= diff - diff // 2

    side = min(cfg["max_slice_size"], max(w, h) + cfg["padding_size"])
    crop = {"center": [cent[1], cent[0]], "size": [side, side]}
    nrow = cfg["nrow"] + 1 if (disp_u - disp_d) >= 12 else cfg["nrow"]

    img_sub = arr[disp_d:disp_u]
    seg_sub = s_arr[disp_d:disp_u].astype(np.float32) if use_seg_overlay else None
    grid = draw_grid_contour(
        img_sub,
        [seg_sub] if seg_sub is not None else [],
        crop=crop,
        color=[(255, 100, 55)],
        nrow=nrow,
        margins=2,
        thickness=1,
        alpha=0.8,
    )
    return (grid, (int(len(non_zero)), int(z_total))) if return_num_seg else grid


def array_to_png_buffer(arr: np.ndarray) -> io.BytesIO:
    """Encode a uint8 RGB/grayscale array into an in-memory PNG ``BytesIO`` stream."""
    buf = io.BytesIO()
    PILImage.fromarray(np.asarray(arr, dtype=np.uint8)).save(buf, format="PNG")
    buf.seek(0)
    return buf


def fit_image_size(img_w: int, img_h: int, max_w: float, max_h: float) -> Tuple[float, float]:
    """Scale ``(img_w, img_h)`` proportionally so both dimensions fit within bounds."""
    if img_w <= 0 or img_h <= 0 or max_w <= 0 or max_h <= 0:
        return (max(1.0, float(max_w)), max(1.0, float(max_h)))
    scale = min(float(max_w) / float(img_w), float(max_h) / float(img_h))
    return (float(img_w) * scale, float(img_h) * scale)


# ---------------------------------------------------------------------------
# Clinical classification and safe formatting helpers
# ---------------------------------------------------------------------------

def get_overall_diagnosis(
    vol: float,
    score: float,
    decision: Optional[bool] = None,
    localized: bool = True,
) -> int:
    """Return binary classification code aligned with ``InferenceResult.decision``."""
    if decision is not None:
        return 1 if bool(decision) else 0
    return 1 if float(score) >= DECISION_THRESHOLD else 0


def classify_case(
    score: float,
    decision: Optional[bool] = None,
    lesion_vol: Optional[float] = None,
    localized: bool = True,
    threshold: float = DECISION_THRESHOLD,
    unicode_capable: bool = True,
    n_seg: Optional[int] = None,
    n_total: Optional[int] = None,
    selection_mode: Optional[str] = None,
    n_selected: Optional[int] = None,
) -> Dict[str, Any]:
    """Build consistent AI classification headline, recommendation, and volume text."""
    is_suspicious = bool(decision) if decision is not None else (float(score) >= threshold)
    vol = 0.0 if lesion_vol is None else float(lesion_vol)
    unit = "cm\u00b3" if unicode_capable else "cm3"

    if is_suspicious:
        code = 1
        headline = "Suspicious for NPC"
        color = "#a32e2c"
        recommendation = "Suspicious for NPC; recommend specialist correlation and clinical follow-up"
    else:
        code = 0
        headline = "Not suspicious for NPC"
        color = "#1e7e5a"
        recommendation = "Not suspicious for NPC by AI screening; correlate clinically"

    if not localized:
        lesion_vol_text = "Not computed (localisation not run)"
        slice_caption = "Representative axial slices (localisation not run)"
    elif vol > 0.0:
        lesion_vol_text = f"{vol:.2f} {unit}"
        if n_seg is not None and n_total is not None and n_seg > 0:
            slice_caption = f"Segmented lesion shown across {n_seg} of {n_total} slices"
        else:
            slice_caption = "Representative axial slices with lesion contour"
    else:
        lesion_vol_text = f"0.00 {unit} (no segmented lesion)"
        slice_caption = "Representative axial slices (no segmented lesion detected)"

    if selection_mode == "primary_tumour_attention":
        k_sel = n_selected if n_selected is not None else 3
        slice_word = "slice" if k_sel == 1 else "slices"
        if n_seg is not None and n_total is not None and n_seg > 0:
            slice_caption = (
                f"Top {k_sel} highest-attention {slice_word} within primary tumour "
                f"(spatial order; lesion in {n_seg} of {n_total} slices)"
            )
        else:
            slice_caption = (
                f"Top {k_sel} highest-attention {slice_word} within primary tumour (spatial order)"
            )
    elif selection_mode == "global_attention":
        k_sel = n_selected if n_selected is not None else 3
        slice_word = "slice" if k_sel == 1 else "slices"
        slice_caption = (
            f"Top {k_sel} highest-attention {slice_word} "
            f"(spatial order; no segmented lesion detected)"
        )

    return {
        "code": code,
        "is_suspicious": is_suspicious,
        "headline": headline,
        "color": color,
        "recommendation": recommendation,
        "lesion_vol_text": lesion_vol_text,
        "slice_caption": slice_caption,
    }


def generate_kv(
    k: Any,
    v: Any,
    unit: str = "",
    color: str = "#000000",
    underline: bool = False,
    bold: bool = False,
    font_name: str = "Courier",
    unicode_capable: bool = True,
) -> str:
    """Format an escaped ReportLab paragraph line for a key-value pair."""
    safe_color = color if isinstance(color, str) and _HEX_COLOR_RE.match(color) else "#000000"
    esc_k = html.escape(safe_text(k, unicode_capable=unicode_capable))
    esc_v = html.escape(safe_text(v, unicode_capable=unicode_capable))
    esc_unit = html.escape(safe_text(unit, unicode_capable=unicode_capable))
    val = f"<u>{esc_v}</u>" if underline else esc_v
    val = f"<b>{val}</b>" if bold else val
    return (
        f'<para face="{html.escape(font_name)}" fontSize=9.5 leading=12 '
        f'color="{safe_color}">{esc_k}: {val}{esc_unit}</para>'
    )


# ---------------------------------------------------------------------------
# ReportLab PDF generation
# ---------------------------------------------------------------------------

if _HAS_REPORTLAB:

    class LineSeparator(Flowable):
        def __init__(self, thickness: float = 0.75, frame_padding: float = 0, color: str = "#cbd5e1"):
            super().__init__()
            self.hAlign = "CENTER"
            self.vAlign = "MIDDLE"
            self.spaceBefore = 4
            self.spaceAfter = 4
            self.thickness = thickness
            self.frame_padding = frame_padding
            self.color = HexColor(color)
            self.span = 0.0

        def wrap(self, aW: float, aH: float) -> Tuple[float, float]:
            self.span = aW
            return (aW, self.thickness)

        def draw(self) -> None:
            canvas = self.canv
            canvas.saveState()
            canvas.setStrokeColor(self.color)
            canvas.setLineWidth(self.thickness)
            canvas.line(-self.frame_padding, 0, self.span + self.frame_padding, 0)
            canvas.restoreState()


    class InteractiveCheckBox(Flowable):
        def __init__(
            self,
            text: str = "",
            name: str = "checkbox",
            tooltip: Optional[str] = None,
            fontsize: float = 9,
            boxsize: float = 9,
            font_name: str = "Helvetica",
        ):
            super().__init__()
            self.text = text
            self.name = name
            self.tooltip = tooltip if tooltip is not None else (text or name)
            self.boxsize = boxsize
            self.fontsize = fontsize
            self.font_name = font_name
            self._leading = max(self.fontsize * 1.35, self.boxsize + 3)

        def draw(self) -> None:
            self.canv.saveState()
            self.canv.setFont(self.font_name, self.fontsize)
            if self.text:
                label_w = self.canv.stringWidth(self.text, self.font_name, self.fontsize)
                self.canv.drawString(0, 1.5, self.text)
                box_x = label_w + 3
            else:
                box_x = 0
            self.canv.translate(box_x, 0)
            self.canv.acroForm.checkbox(
                checked=False,
                y=0,
                buttonStyle="check",
                name=self.name,
                tooltip=self.tooltip,
                relative=True,
                size=self.boxsize,
            )
            self.canv.restoreState()

        def wrap(self, availWidth: float, availHeight: float) -> Tuple[float, float]:
            return (availWidth, self._leading)


    class InteractiveTextField(Flowable):
        def __init__(
            self,
            default_text: str = "",
            width: float = 240,
            height: float = 68,
            field_name: str = "clinical_comment",
            left_indent: float = 0,
            font_name: str = "Courier",
        ):
            super().__init__()
            self.text = default_text
            self.width = width
            self.height = height
            self.field_name = field_name
            self.left_indent = left_indent
            self.font_name = font_name

        def draw(self) -> None:
            self.canv.saveState()
            if self.left_indent:
                self.canv.translate(self.left_indent, 0)
            self.canv.acroForm.textfieldRelative(
                name=self.field_name,
                tooltip="Clinical review comments",
                value=self.text,
                maxlen=1000,
                fieldFlags="multiline",
                height=self.height,
                width=self.width,
                forceBorder=True,
                fontSize=9,
                borderWidth=0.75,
                borderColor=HexColor("#94a3b8"),
                fontName=self.font_name,
                fillColor=Color(0.96, 0.97, 0.98),
            )
            self.canv.restoreState()

        def wrap(self, aW: float, aH: float) -> Tuple[float, float]:
            return (min(self.width, aW), self.height)


    class ReportGen_NPC_Screening(Canvas):
        def __init__(
            self,
            *args: Any,
            branding: Optional[Dict[str, Any]] = None,
            **kwargs: Any,
        ):
            super().__init__(*args, **kwargs)
            self.fonts = register_fonts()
            self.unicode_capable = bool(self.fonts["unicode_capable"])
            self.setFont(self.fonts["serif"], 10)

            self.branding = branding if branding is not None else resolve_branding()
            self.page_setting: Dict[str, Any] = {
                "size": A4,
                "width": A4[0],
                "height": A4[1],
                "margin": 36.0,
                "padding": 6.0,
                "footer_height": 34.0,
            }
            frame_w = A4[0] - 2.0 * self.page_setting["margin"]
            frame_h = A4[1] - 2.0 * self.page_setting["margin"]
            self.page_setting["frame_size"] = (frame_w, frame_h)
            self.page_setting["frame_corner"] = (
                self.page_setting["margin"],
                self.page_setting["margin"],
                A4[0] - self.page_setting["margin"],
                A4[1] - self.page_setting["margin"],
            )
            self.image_setting = {"max_slice_size": 400, "padding_size": 150, "nrow": 3, "n": 3}

            self._dicom_tags: Dict[str, Any] = {}
            self.data_display: Dict[str, Any] = {}
            self.diagnosis_overall: Optional[int] = None

        def _make_style(self, name: str, **kwargs: Any) -> ParagraphStyle:
            return ParagraphStyle(name=name, **kwargs)

        def _draw_ruo_footer(self, page_num: int, total_pages: int) -> None:
            margin = self.page_setting["margin"]
            width = self.page_setting["width"]
            footer_w = width - 2.0 * margin
            footer_y = 18.0
            footer_h = 30.0

            self.saveState()
            self.setFillColor(HexColor("#f1f5f9"))
            self.setStrokeColor(HexColor("#cbd5e1"))
            self.setLineWidth(0.75)
            self.rect(margin, footer_y, footer_w, footer_h, stroke=1, fill=1)

            footer_style = self._make_style(
                "RUOFooter",
                fontName=self.fonts["sans"],
                fontSize=7.2,
                leading=9.2,
                textColor=HexColor("#334155"),
            )
            text = (
                f"<b>RESEARCH USE ONLY:</b> {html.escape(RUO_DISCLAIMER)} "
                f"<i>(Page {page_num} of {total_pages})</i>"
            )
            p = Paragraph(text, footer_style)
            p.wrapOn(self, footer_w - 64.0, footer_h - 4.0)
            p.drawOn(self, margin + 6.0, footer_y + 5.0)

            self.setFont(self.fonts["sans_bold"], 7.5)
            self.setFillColor(HexColor("#475569"))
            self.drawRightString(margin + footer_w - 6.0, footer_y + 11.0, f"{page_num}/{total_pages}")
            self.restoreState()

        def build_frames(self) -> None:
            margin = self.page_setting["margin"]
            width, height = self.page_setting["size"]
            frame_w, frame_h = self.page_setting["frame_size"]
            footer_top = 56.0
            header_h = 1.9 * 72.0
            header_y = height - margin - header_h
            header_half_w = frame_w / 2.0

            # Four visible structural frames matching the original layout:
            # 1) logo_frame (top-left), 2) patient_frame (top-right, seamlessly touching),
            # 3) body_frame (full-width Page 1 body below header down to footer),
            # 4) frame_p2 (full-width Page 2 frame above RUO footer).
            self.logo_frame = Frame(
                margin,
                header_y,
                header_half_w,
                header_h,
                showBoundary=1,
                leftPadding=6,
                bottomPadding=4,
                rightPadding=6,
                topPadding=4,
            )
            self.patient_frame = Frame(
                margin + header_half_w,
                header_y,
                header_half_w,
                header_h,
                showBoundary=1,
                leftPadding=6,
                bottomPadding=4,
                rightPadding=6,
                topPadding=4,
            )
            self.body_frame = Frame(
                margin,
                footer_top,
                frame_w,
                header_y - footer_top,
                showBoundary=1,
                leftPadding=6,
                bottomPadding=6,
                rightPadding=6,
                topPadding=6,
            )
            self.body_frame.drawBoundary(self)

            # Non-overlapping internal layout frames (showBoundary=0) inside body_frame.
            inner_pad = 6.0
            inner_x = margin + inner_pad
            inner_w = frame_w - 2.0 * inner_pad
            inner_bottom = footer_top + inner_pad
            inner_top = header_y - inner_pad
            col_gap = 8.0
            col_w = (inner_w - col_gap) / 2.0
            bottom_h = 264.0
            middle_y = inner_bottom + bottom_h + 6.0
            middle_h = max(120.0, inner_top - middle_y)

            self.saveState()
            self.setStrokeColor(HexColor("#cbd5e1"))
            self.setLineWidth(0.75)
            self.line(inner_x, middle_y - 3.0, inner_x + inner_w, middle_y - 3.0)
            self.restoreState()

            self.frame = Frame(
                inner_x,
                middle_y,
                inner_w,
                middle_h,
                showBoundary=0,
                leftPadding=2,
                bottomPadding=2,
                rightPadding=2,
                topPadding=2,
            )
            self.impression_frame = Frame(
                inner_x,
                inner_bottom,
                col_w,
                bottom_h,
                showBoundary=0,
                leftPadding=2,
                bottomPadding=2,
                rightPadding=2,
                topPadding=2,
            )
            self.table_frame = Frame(
                inner_x + col_w + col_gap,
                inner_bottom,
                col_w,
                bottom_h,
                showBoundary=0,
                leftPadding=0,
                bottomPadding=0,
                rightPadding=0,
                topPadding=0,
            )
            self.frame_p2 = Frame(
                margin,
                footer_top,
                frame_w,
                height - margin - footer_top,
                showBoundary=1,
                leftPadding=6,
                bottomPadding=6,
                rightPadding=6,
                topPadding=6,
            )

            logo_flowables: List[Flowable] = []
            logo_bytes = self.branding.get("logo_bytes")
            if logo_bytes:
                try:
                    with PILImage.open(io.BytesIO(logo_bytes)) as pil_logo:
                        lw, lh = pil_logo.size
                    disp_w, disp_h = fit_image_size(lw, lh, header_half_w - 20.0, 48.0)
                    img_obj = Image(io.BytesIO(logo_bytes), width=disp_w, height=disp_h)
                    img_obj.hAlign = "CENTER"
                    logo_flowables.append(img_obj)
                    logo_flowables.append(Spacer(1, 3))
                except Exception as exc:
                    logger.warning("Failed to render report logo: %s", exc)

            inst = html.escape(safe_text(self.branding.get("institution", DEFAULT_INSTITUTION), self.unicode_capable))
            dept = html.escape(safe_text(self.branding.get("department", DEFAULT_DEPARTMENT), self.unicode_capable))
            header_style = self._make_style(
                "LogoHeader",
                fontName=self.fonts["serif"],
                fontSize=9.0,
                leading=11.5,
                alignment=1,
                textColor=HexColor("#1e293b"),
            )
            logo_text = Paragraph(
                f"<b>{inst}</b><br/>"
                f"<b>{dept}</b><br/>"
                "MRI Nasopharyngeal Carcinoma Screening<br/>"
                "<i>Artificial Intelligence Detection Program</i>",
                header_style,
            )
            logo_flowables.append(logo_text)
            self.logo_frame.addFromList(logo_flowables, self)

        def enrich_patient_data(self) -> None:
            tags = self._dicom_tags or {}
            d = self.data_display
            items: List[Tuple[str, str]] = [
                ("Case ID", str(d.get("case_id") or "N/A")),
                ("Name", str(tags.get("PatientName") or "N/A")),
                ("Patient ID", str(tags.get("PatientID") or "N/A")),
                ("Sex / Age", f"{tags.get('PatientSex') or 'N/A'} / {tags.get('PatientAge') or 'N/A'}"),
                ("Scan date", str(tags.get("StudyDate") or "N/A")),
                ("Scanner", str(tags.get("StationName") or "N/A")),
                ("Protocol", str(tags.get("protocol") or tags.get("ProtocolName") or "N/A")),
            ]

            series_desc = tags.get("SeriesDescription") or tags.get("description") or ""
            modality = tags.get("Modality") or tags.get("modality") or ""
            series_num = tags.get("SeriesNumber") or tags.get("series_number") or ""
            if series_desc:
                items.append(("Series", str(series_desc)))
            if modality or series_num:
                mod_str = str(modality or "N/A")
                if series_num:
                    mod_str = f"{mod_str} (#{series_num})"
                items.append(("Modality / #", mod_str))
            items.append(("Generated", datetime.datetime.now().strftime("%Y-%m-%d %H:%M")))

            k_style = self._make_style(
                "MetaKey",
                fontName=self.fonts["sans_bold"],
                fontSize=7.4,
                leading=9.2,
                textColor=HexColor("#475569"),
            )
            v_style = self._make_style(
                "MetaVal",
                fontName=self.fonts["sans"],
                fontSize=7.4,
                leading=9.2,
                textColor=HexColor("#0f172a"),
            )
            rows = [
                [
                    Paragraph(html.escape(safe_text(k, self.unicode_capable)), k_style),
                    Paragraph(html.escape(safe_text(v, self.unicode_capable)), v_style),
                ]
                for k, v in items
            ]
            col_w = self.patient_frame._width - 12.0
            meta_table = Table(rows, colWidths=[64.0, max(100.0, col_w - 64.0)])
            meta_table.setStyle(
                TableStyle(
                    [
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 1.0),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.0),
                        ("LEFTPADDING", (0, 0), (-1, -1), 2.0),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 2.0),
                        ("LINEBELOW", (0, 0), (-1, -2), 0.25, HexColor("#e2e8f0")),
                    ]
                )
            )
            self.patient_frame.addFromList([meta_table], self)

        def enrich_mri_frame(self) -> None:
            d = self.data_display
            score = float(d.get("diagnosis_dl", 0.0) or 0.0)
            lesion_vol = float(d.get("lesion_vol", 0.0) or 0.0)
            localized = bool(d.get("localized", False))
            decision = d.get("decision")

            self.diagnosis_overall = get_overall_diagnosis(
                lesion_vol, score, decision=decision, localized=localized
            )

            img_obj = d.get("image")
            seg_obj = d.get("segment")
            volume = d.get("volume")
            attention = d.get("attention")
            seg_3d = d.get("segmentation")
            selection_mode: Optional[str] = None
            n_selected: Optional[int] = None

            use_attention_selection = False
            if volume is not None and attention is not None:
                try:
                    vol_arr = np.asarray(volume)
                    attn_arr = np.asarray(attention)
                    if vol_arr.ndim == 3 and vol_arr.shape[-1] > 0:
                        if (attn_arr.ndim == 4 and attn_arr.shape[1:] == vol_arr.shape) or (
                            attn_arr.ndim == 3 and attn_arr.shape == vol_arr.shape
                        ):
                            use_attention_selection = True
                except Exception as exc:
                    logger.warning("Invalid volume/attention arrays for Page 1 selection: %s", exc)

            if use_attention_selection:
                valid_seg_3d = None
                if seg_3d is not None:
                    seg_arr = np.asarray(seg_3d)
                    if seg_arr.shape == np.asarray(volume).shape:
                        valid_seg_3d = seg_arr
                    else:
                        logger.warning(
                            "Ignoring canonical segmentation with shape %s (expected %s)",
                            seg_arr.shape,
                            np.asarray(volume).shape,
                        )
                try:
                    im, selected_indices, sel_meta = draw_attention_selected_grid(
                        volume,
                        attention,
                        segmentation=valid_seg_3d,
                        n=self.image_setting["n"],
                        image_setting=self.image_setting,
                    )
                    selection_mode = sel_meta["mode"]
                    n_selected = len(selected_indices)
                    sn = (sel_meta["n_seg_slices"], sel_meta["n_total_slices"])
                except Exception as exc:
                    logger.error("Attention-based Page 1 slice selection failed, falling back: %s", exc)
                    use_attention_selection = False

            if not use_attention_selection:
                try:
                    im_res = draw_image_grid(
                        img_obj,
                        seg_obj,
                        return_num_seg=True,
                        image_setting=self.image_setting,
                        is_suspicious=bool(self.diagnosis_overall),
                    )
                    im, sn = im_res if isinstance(im_res, tuple) else (im_res, (0, 0))
                except Exception as exc:
                    logger.error("Image draw failed: %s", exc)
                    im = make_placeholder_image("MRI preview unavailable")
                    sn = (0, 0)

            classification = classify_case(
                score=score,
                decision=decision,
                lesion_vol=lesion_vol,
                localized=localized,
                unicode_capable=self.unicode_capable,
                n_seg=sn[0],
                n_total=sn[1],
                selection_mode=selection_mode,
                n_selected=n_selected,
            )
            color = classification["color"]
            warnings_list = [str(w) for w in (d.get("warnings") or []) if w]

            story: List[Flowable] = []
            if warnings_list:
                warn_style = self._make_style(
                    "WarnBox",
                    fontName=self.fonts["sans"],
                    fontSize=7.8,
                    leading=9.6,
                    textColor=HexColor("#78350f"),
                )
                warn_html = "<b>Pipeline Warnings:</b> " + " | ".join(
                    html.escape(safe_text(w, self.unicode_capable)) for w in warnings_list
                )
                warn_tbl = Table(
                    [[Paragraph(warn_html, warn_style)]],
                    colWidths=[self.frame._width - 6.0],
                )
                warn_tbl.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, -1), HexColor("#fff8e1")),
                            ("LINEBEFORE", (0, 0), (0, -1), 3.0, HexColor("#d97706")),
                            ("BOX", (0, 0), (-1, -1), 0.5, HexColor("#fcd34d")),
                            ("TOPPADDING", (0, 0), (-1, -1), 3.0),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
                            ("LEFTPADDING", (0, 0), (-1, -1), 6.0),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 6.0),
                        ]
                    )
                )
                story.append(warn_tbl)
                story.append(Spacer(1, 4))

            headline_style = self._make_style(
                "Headline",
                fontName=self.fonts["serif_bold"],
                fontSize=12.0,
                leading=14.0,
                textColor=HexColor(color),
            )
            caption_style = self._make_style(
                "SliceCaption",
                fontName=self.fonts["sans"],
                fontSize=8.0,
                leading=10.0,
                textColor=HexColor("#475569"),
            )
            story.append(
                Paragraph(
                    f"{html.escape(classification['headline'])} "
                    f"(P(malignant) = {score:.3f})",
                    headline_style,
                )
            )
            story.append(
                Paragraph(
                    html.escape(safe_text(classification["slice_caption"], self.unicode_capable)),
                    caption_style,
                )
            )
            story.append(Spacer(1, 3))

            im_h, im_w = im.shape[:2]
            max_img_w = self.frame._width - 6.0
            max_img_h = 148.0 if warnings_list else 180.0
            disp_w, disp_h = fit_image_size(im_w, im_h, max_img_w, max_img_h)
            img_flow = Image(array_to_png_buffer(im), width=disp_w, height=disp_h)
            img_flow.hAlign = "CENTER"
            story.append(img_flow)
            story.append(LineSeparator(0.75, 0))

            section_title = self._make_style(
                "SectionTitle",
                fontName=self.fonts["serif_bold"],
                fontSize=10.5,
                leading=13.0,
                textColor=HexColor("#0f172a"),
            )
            story.append(Paragraph("<u>Findings &amp; Execution Summary</u>", section_title))
            story.append(
                Paragraph(
                    generate_kv(
                        "Lesion volume",
                        classification["lesion_vol_text"],
                        font_name=self.fonts["mono"],
                        unicode_capable=self.unicode_capable,
                    )
                )
            )
            story.append(
                Paragraph(
                    generate_kv(
                        "Deep learning score",
                        f"{score:.3f}",
                        underline=True,
                        font_name=self.fonts["mono"],
                        unicode_capable=self.unicode_capable,
                    )
                )
            )
            story.append(
                Paragraph(
                    generate_kv(
                        "AI assessment",
                        classification["recommendation"],
                        color=color,
                        bold=True,
                        font_name=self.fonts["mono"],
                        unicode_capable=self.unicode_capable,
                    )
                )
            )

            input_hash = str(d.get("input_hash") or "N/A")
            hash_short = input_hash[:12] if input_hash != "N/A" else "N/A"
            exec_meta = (
                f"normalized={'yes' if d.get('normalized') else 'no'} | "
                f"localized={'yes' if localized else 'no'} | "
                f"dual_crop={'yes' if d.get('dual_crop') else 'no'} | "
                f"lr_merge={'yes' if d.get('lr_merge') else 'no'} | "
                f"device={d.get('device') or 'N/A'} | "
                f"hash={hash_short}"
            )
            meta_style = self._make_style(
                "ExecMeta",
                fontName=self.fonts["sans"],
                fontSize=7.4,
                leading=9.5,
                textColor=HexColor("#475569"),
            )
            story.append(
                Paragraph(
                    f"<b>Execution:</b> {html.escape(safe_text(exec_meta, self.unicode_capable))}",
                    meta_style,
                )
            )
            self.frame.addFromList(story, self)

            # Bottom left column: Clinical Impression AcroForms
            imp_story: List[Flowable] = []
            imp_story.append(Paragraph("<u>Clinical Impression</u>", section_title))
            imp_story.append(Spacer(1, 3))

            label_style = self._make_style(
                "FormLabel",
                fontName=self.fonts["sans_bold"],
                fontSize=8.5,
                leading=11.0,
                textColor=HexColor("#1e293b"),
            )
            imp_story.append(Paragraph("Grade:", label_style))
            grade_items = ["1", "2", "3", "4", "5", "5b", "5c"]
            grade_boxes = [
                InteractiveCheckBox(
                    text=g,
                    name=f"grade_{g}",
                    tooltip=f"NPC Grade {g}",
                    fontsize=8.5,
                    boxsize=8.5,
                    font_name=self.fonts["mono"],
                )
                for g in grade_items
            ]
            grade_table = Table([grade_boxes], colWidths=[34.0] * len(grade_items))
            grade_table.hAlign = "LEFT"
            grade_table.setStyle(
                TableStyle(
                    [
                        ("LEFTPADDING", (0, 0), (-1, -1), 1.0),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 1.0),
                        ("TOPPADDING", (0, 0), (-1, -1), 1.0),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.0),
                    ]
                )
            )
            imp_story.append(grade_table)
            imp_story.append(Spacer(1, 3))

            imp_story.append(Paragraph("Impression:", label_style))
            opt_style = self._make_style(
                "ActionOption",
                fontName=self.fonts["sans"],
                fontSize=8.3,
                leading=10.5,
                textColor=HexColor("#0f172a"),
            )
            arrow = "\u2192" if self.unicode_capable else "->"
            impression_options = [
                ("impression_grade_1", f"NPC {arrow} Referral to endoscopist"),
                ("impression_grade_2", f"Ambiguous {arrow} Referral to endoscopist"),
                ("impression_grade_3", "Benign hyperplasia"),
                ("impression_grade_4", "Normal nasopharynx"),
            ]
            action_rows = [
                [
                    InteractiveCheckBox(
                        text="",
                        name=field_name,
                        tooltip=opt_text,
                        fontsize=8.0,
                        boxsize=8.5,
                        font_name=self.fonts["sans"],
                    ),
                    Paragraph(html.escape(opt_text), opt_style),
                ]
                for field_name, opt_text in impression_options
            ]
            action_table = Table(action_rows, colWidths=[16.0, self.impression_frame._width - 22.0], rowHeights=14.0)
            action_table.hAlign = "LEFT"
            action_table.setStyle(
                TableStyle(
                    [
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 1.0),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 1.0),
                        ("TOPPADDING", (0, 0), (-1, -1), 0.5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 0.5),
                    ]
                )
            )
            imp_story.append(action_table)
            imp_story.append(Spacer(1, 4))

            imp_story.append(Paragraph("Comment:", label_style))
            imp_story.append(Spacer(1, 2))
            imp_story.append(
                InteractiveTextField(
                    default_text="",
                    width=self.impression_frame._width - 10.0,
                    height=68.0,
                    field_name="clinical_comment",
                    left_indent=0,
                    font_name=self.fonts["mono"],
                )
            )
            self.impression_frame.addFromList(imp_story, self)

            # Bottom right column: King AD et al. (2020) Grading Table
            self.table_frame.addFromList([self.draw_grading_table()], self)

        def draw_grading_table(self) -> Flowable:
            """Grading criteria reference table (King AD et al., 2020)."""
            data = [
                ["Grading system reference (King AD et al., 2020)"],
                ["<b>Grade</b>", "<b>Walls</b>", "<b>Adenoid</b>"],
                ["1: normal", "- thin wall (1-3mm)", "- absent / vestigial tags / nubbin"],
                [
                    "2: probably benign hyperplasia",
                    "- diffuse thickening (&gt;3mm), symmetric size, signal intensity and contour",
                    "- composed of Thornwaldt cyst / multiple cysts",
                ],
                [
                    "3: indeterminate",
                    "- diffuse thickening (&gt;3mm)<br/>- asymmetric size, signal intensity, or contour (non-expansile)",
                    "- symmetric size, signal intensity, and contour",
                ],
                [
                    "4: suspicious for NPC",
                    "- diffuse thickening (&gt;3mm)<br/>- asymmetric size, signal intensity, or contour (expansile)",
                    "- asymmetric size, signal intensity, or contour",
                ],
                ["5: probably NPC", "- focal mass", "no grade for plain scan"],
                ["5b", "- spread outside of the nasopharynx (superficial or deep)"],
                ["5c", "- metastatic retropharyngeal or upper cervical nodes."],
            ]

            body_style = self._make_style(
                "GradingBody",
                fontName=self.fonts["sans"],
                fontSize=7.0,
                leading=8.6,
                textColor=HexColor("#0f172a"),
                spaceBefore=0,
                spaceAfter=0,
                leftIndent=0,
            )
            title_style = self._make_style(
                "GradingTitle",
                fontName=self.fonts["serif_italic"],
                fontSize=8.0,
                leading=10.0,
                alignment=1,
                textColor=HexColor("#1e293b"),
            )

            table_rows = [[Paragraph(cell, body_style) for cell in row] for row in data]
            table_rows[0][0] = Paragraph(
                "<i>Table: Grading system reference (King AD et al., 2020)</i>",
                title_style,
            )

            table_style = TableStyle(
                [
                    ("LINEABOVE", (0, 1), (-1, 1), 1.0, HexColor("#0f172a")),
                    ("LINEABOVE", (0, 2), (-1, 2), 0.5, HexColor("#475569")),
                    ("LINEBELOW", (0, -1), (-1, -1), 1.0, HexColor("#0f172a")),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 3.0),
                    ("TOPPADDING", (0, 0), (-1, 0), 2.0),
                    ("BOTTOMPADDING", (0, 1), (-1, -1), 1.5),
                    ("TOPPADDING", (0, 1), (-1, -1), 1.5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor("#ffffff"), HexColor("#f5f3e7")]),
                    ("VALIGN", (0, 1), (-1, -1), "TOP"),
                    ("ALIGN", (0, 0), (-1, 0), "CENTER"),
                    ("SPAN", (1, -2), (-1, -2)),
                    ("SPAN", (1, -1), (-1, -1)),
                    ("SPAN", (0, 0), (-1, 0)),
                ]
            )
            # Total width = 52 + 98 + 96 = 246 pt <= 251.64 pt table_frame width
            tbl = Table(table_rows, style=table_style, colWidths=[52.0, 98.0, 96.0])
            padded = TopPadder(tbl)
            padded.hAlign = "RIGHT"
            return padded

        def _has_second_page(self) -> bool:
            d = self.data_display
            has_attention = d.get("attention") is not None and d.get("volume") is not None
            return bool(has_attention or d.get("segment") is not None)

        def enrich_second_page(self, total_pages: int) -> None:
            if not self._has_second_page():
                return
            d = self.data_display
            seg = d.get("segment")
            attention, volume = d.get("attention"), d.get("volume")
            has_attention = attention is not None and volume is not None

            self.showPage()
            pid = (self._dicom_tags or {}).get("PatientID") or d.get("case_id") or "N/A"
            esc_pid = html.escape(safe_text(pid, self.unicode_capable))

            if has_attention:
                im = make_attention_grid(volume, attention)
                title = f"Grid of all slices with self-attention overlay (ID: {esc_pid})"
            else:
                mode = 2 if self.diagnosis_overall else 3
                try:
                    im = draw_image_grid(
                        d.get("image"),
                        seg,
                        mode=mode,
                        image_setting=self.image_setting,
                        is_suspicious=bool(self.diagnosis_overall),
                    )
                except Exception as exc:
                    logger.error("Second page draw failed, falling back to tissue mask: %s", exc)
                    im = draw_image_grid(
                        d.get("image"),
                        seg,
                        mode=3,
                        image_setting=self.image_setting,
                        is_suspicious=bool(self.diagnosis_overall),
                    )
                title = f"Grid of all segmented slices (ID: {esc_pid})"

            title_style = self._make_style(
                "Page2Title",
                fontName=self.fonts["serif_bold"],
                fontSize=12.0,
                leading=15.0,
                alignment=1,
                textColor=HexColor("#0f172a"),
            )
            im_h, im_w = im.shape[:2]
            max_w = self.frame_p2._width - 16.0
            max_h = self.frame_p2._height - 60.0
            disp_w, disp_h = fit_image_size(im_w, im_h, max_w, max_h)
            img_flow = Image(array_to_png_buffer(im), width=disp_w, height=disp_h)
            img_flow.hAlign = "CENTER"

            story: List[Flowable] = [
                Paragraph(title, title_style),
                LineSeparator(0.75, 0),
                img_flow,
                LineSeparator(0.75, 0),
            ]
            self.frame_p2.addFromList(story, self)
            self._draw_ruo_footer(2, total_pages)

        def draw(self) -> None:
            total_pages = 2 if self._has_second_page() else 1
            self.build_frames()
            self.enrich_patient_data()
            self.enrich_mri_frame()
            self._draw_ruo_footer(1, total_pages)
            self.enrich_second_page(total_pages)
            self.showPage()
            self.save()


def generate_report(
    res: Any,
    output_path: Union[str, Path],
    *,
    institution: Optional[str] = None,
    department: Optional[str] = None,
    logo_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Generate a clinical-style PDF report from an ``InferenceResult``."""
    if not _HAS_REPORTLAB:
        raise ImportError(
            "reportlab is required to generate PDF reports. "
            "Install it via `pip install reportlab` or `pip install .[report]`."
        )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seg_img = getattr(res, "segmentation_image", None)
    lesion_vol = compute_lesion_volume_cm3(seg_img)
    display_img = extract_display_image(res)
    localized = (seg_img is not None) or (getattr(res, "segmentation", None) is not None)

    data = {
        "case_id": getattr(res, "case_id", "N/A"),
        "lesion_vol": lesion_vol,
        "diagnosis_dl": getattr(res, "score", 0.0),
        "decision": getattr(res, "decision", None),
        "normalized": getattr(res, "normalized", False),
        "localized": localized,
        "dual_crop": getattr(res, "dual_crop", False),
        "lr_merge": getattr(res, "lr_merge", False),
        "device": getattr(res, "device", "N/A"),
        "input_hash": getattr(res, "input_hash", "N/A"),
        "warnings": list(getattr(res, "warnings", None) or []),
        "attention": getattr(res, "attention", None),
        "volume": getattr(res, "volume", None),
        "segmentation": getattr(res, "segmentation", None),
        "image": display_img,
        "segment": seg_img,
    }

    branding = resolve_branding(
        institution=institution,
        department=department,
        logo_path=logo_path,
    )
    canvas = ReportGen_NPC_Screening(str(out_path), branding=branding)
    canvas._dicom_tags = dict(getattr(res, "dicom_tags", None) or {})
    canvas.data_display = data
    canvas.draw()
    return out_path
