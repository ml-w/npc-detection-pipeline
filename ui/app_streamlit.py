"""Streamlit front-end: score + slice browser + self-attention overlay + tumour outline.

Run from the ``ui`` directory so ``.streamlit/config.toml`` (dark PACS theme) is picked up::

    streamlit run app_streamlit.py                    # real model

Everything the viewer draws is rendered by cached functions keyed on a per-result id plus the display settings, so
moving the slice slider or toggling a setting only recomputes what actually changed.
"""
import csv
import html
import io
import math
import os
import re
import shutil
import sys
import tempfile
import uuid
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st
from packaging.version import Version
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
_VIEWER_DIR = HERE.parent / "discrimination_module" / "ui" / "results_viewer"
if str(_VIEWER_DIR) not in sys.path:
    sys.path.insert(0, str(_VIEWER_DIR))

from inference_api import (  # noqa: E402
    CaseOutcome,
    InputError,
    ModelUnavailableError,
    axial_view,
    clear_all_caches,
    cleanup_temp_dirs,
    detect_input,
    detect_input_summary,
    export_segmentation,
    list_dicom_series,
    reduce_attention,
    run_inference_batch,
)
from visualization import apply_jet_colormap, draw_contour  # noqa: E402

try:
    from pacs_series_server import clear_pacs_store, register_pacs_case  # noqa: E402
except ImportError:
    clear_pacs_store = None
    register_pacs_case = None

try:
    from pacs_viewer import render_pacs_viewer  # noqa: E402
except ImportError:
    render_pacs_viewer = None

# accept_multiple_files="directory" (folder upload) exists since Streamlit 1.49.0; older versions raise a TypeError.
_FOLDER_UPLOAD_OK = Version(st.__version__) >= Version("1.49.0")

OUTLINE_WIDTH = {1: 1, 2: 2}          # image scale -> contour thickness in output pixels
GRID_COLS = 5

INTRO = (
    "This pipeline detects nasopharyngeal carcinoma (NPC) on T2-weighted fat-suppressed MRI. "
    "Upload a NIfTI or DICOM case below; results and attention maps appear once inference completes. "
    "Multiple-case batch processing is supported."
)
STEPS = [
    ("1", "Normalise", "Nyul intensity normalisation and tissue mask"),
    ("2", "Localise", "Coarse, grow, fine tumour segmentation"),
    ("3", "Discriminate", "Malignancy score and self-attention maps"),
]

BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

:root {
  --npc-bg: #11141B;
  --npc-surface: #171B24;
  --npc-surface-2: #1E2430;
  --npc-ink: #EEF0F6;
  --npc-muted: #9BA3B5;
  --npc-line: #272D3C;
  --npc-accent: #6C5EC2;
  --npc-accent-ink: #A69AEF;
  --npc-pos: #F87171;
  --npc-pos-bg: #2E1A1E;
  --npc-neg: #34D399;
  --npc-neg-bg: #132A22;
  --npc-warn: #FBBF24;
  --npc-warn-bg: #2D2412;
  --npc-track: #252B3B;
  color-scheme: dark;
}

html, body, .stApp {
  font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
  max-width: 1240px;
  padding-top: 20px;
  padding-bottom: 48px;
}

header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
#MainMenu, footer { visibility: hidden; }

h1, h2, h3, h4 {
  letter-spacing: -0.015em;
  color: var(--npc-ink);
}

.npc-header {
  display: flex;
  align-items: center;
  gap: 16px;
  padding: 8px 0 12px 0;
}
.npc-mark {
  width: 56px;
  height: 56px;
  flex-shrink: 0;
  color: var(--npc-ink);
  background: var(--npc-surface);
  border: 1px solid var(--npc-line);
  border-radius: 12px;
  padding: 6px;
}
.npc-title-row {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.npc-title {
  font-size: 1.5rem;
  font-weight: 700;
  line-height: 1.2;
  color: var(--npc-ink);
  margin: 0;
}
.npc-subtitle {
  font-size: 0.9rem;
  color: var(--npc-muted);
  margin: 2px 0 0 0;
}
.npc-ruo-badge {
  display: inline-flex;
  align-items: center;
  padding: 2px 10px;
  border-radius: 999px;
  border: 1px solid var(--npc-line);
  background: var(--npc-surface);
  color: var(--npc-muted);
  font-size: 0.75rem;
  font-weight: 500;
}

.npc-intro {
  color: var(--npc-muted);
  line-height: 1.55;
  font-size: 0.92rem;
  margin: 4px 0 0 0;
}
.npc-steps {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 12px;
  margin: 12px 0 8px 0;
}
.npc-step {
  border: 1px solid var(--npc-line);
  border-radius: 8px;
  padding: 12px 14px;
  background: var(--npc-surface);
}
.npc-step .n {
  display: inline-block;
  width: 20px;
  height: 20px;
  line-height: 20px;
  text-align: center;
  border-radius: 50%;
  background: var(--npc-accent);
  color: #FFFFFF;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.75rem;
  font-weight: 600;
  margin-right: 8px;
}
.npc-step .t {
  font-weight: 600;
  color: var(--npc-ink);
  font-size: 0.9rem;
}
.npc-step .d {
  display: block;
  color: var(--npc-muted);
  font-size: 0.82rem;
  margin-top: 4px;
}

.npc-section {
  font-size: 0.95rem;
  font-weight: 600;
  color: var(--npc-ink);
  border-bottom: 1px solid var(--npc-line);
  padding-bottom: 6px;
  margin: 20px 0 12px 0;
}
.npc-hint {
  color: var(--npc-muted);
  font-size: 0.84rem;
  margin: 4px 0 8px 0;
}
.npc-inline-badge {
  display: inline-flex;
  align-items: center;
  padding: 4px 10px;
  border-radius: 6px;
  border: 1px solid var(--npc-line);
  background: var(--npc-surface-2);
  color: var(--npc-muted);
  font-size: 0.82rem;
  font-weight: 500;
  margin: 4px 0 8px 0;
}

[data-testid="stFileUploaderDropzone"] {
  border: 1.5px dashed var(--npc-line);
  border-radius: 10px;
  background: var(--npc-surface-2);
}

.npc-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 12px;
  margin: 8px 0 12px 0;
}
.npc-kpi {
  border: 1px solid var(--npc-line);
  border-radius: 8px;
  padding: 10px 14px;
  background: var(--npc-surface);
}
.npc-kpi-label {
  font-size: 0.78rem;
  color: var(--npc-muted);
  font-weight: 500;
}
.npc-kpi-val {
  font-family: 'IBM Plex Mono', monospace;
  font-variant-numeric: tabular-nums;
  font-size: 1.35rem;
  font-weight: 600;
  color: var(--npc-ink);
  margin-top: 2px;
}
.npc-kpi-val.pos { color: var(--npc-pos); }
.npc-kpi-val.neg { color: var(--npc-neg); }

.npc-card {
  border: 1px solid var(--npc-line);
  border-radius: 12px;
  padding: 18px 20px 16px 20px;
  background: var(--npc-surface);
}
.npc-card-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}
.npc-k {
  color: var(--npc-muted);
  font-size: 0.82rem;
  font-weight: 500;
}
.npc-prob {
  font-family: 'IBM Plex Mono', monospace;
  font-variant-numeric: tabular-nums;
  font-size: 2.75rem;
  font-weight: 700;
  line-height: 1.05;
  color: var(--npc-ink);
  margin-top: 2px;
}
.npc-badges {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.npc-badge {
  padding: 6px 12px;
  border-radius: 999px;
  font-weight: 600;
  font-size: 0.9rem;
}
.npc-badge.pos { color: var(--npc-pos); background: var(--npc-pos-bg); }
.npc-badge.neg { color: var(--npc-neg); background: var(--npc-neg-bg); }
.npc-badge.borderline { color: var(--npc-warn); background: var(--npc-warn-bg); font-size: 0.8rem; }
.npc-badge.dual {
  color: var(--npc-accent-ink);
  background: var(--npc-surface-2);
  border: 1px solid var(--npc-line);
  font-size: 0.8rem;
}

.npc-gauge {
  position: relative;
  height: 10px;
  border-radius: 999px;
  background: var(--npc-track);
  margin-top: 14px;
  overflow: visible;
}
.npc-gauge .zone-borderline {
  position: absolute;
  top: 0;
  left: 40%;
  width: 20%;
  height: 100%;
  background: var(--npc-warn-bg);
  border-left: 1px dashed var(--npc-warn);
  border-right: 1px dashed var(--npc-warn);
  opacity: 0.85;
}
.npc-gauge .fill {
  position: relative;
  z-index: 1;
  height: 100%;
  border-radius: 999px;
  background: var(--npc-accent);
}
.npc-gauge .mark {
  position: absolute;
  z-index: 2;
  top: -4px;
  width: 2px;
  height: 18px;
  background: var(--npc-ink);
  border-radius: 2px;
}
.npc-scale {
  display: flex;
  justify-content: space-between;
  color: var(--npc-muted);
  font-family: 'IBM Plex Mono', monospace;
  font-variant-numeric: tabular-nums;
  font-size: 0.74rem;
  margin-top: 6px;
}

.npc-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 14px;
}
.npc-chip {
  border: 1px solid var(--npc-line);
  background: var(--npc-surface-2);
  border-radius: 6px;
  padding: 3px 10px;
  color: var(--npc-muted);
  font-size: 0.8rem;
}
.npc-chip b {
  color: var(--npc-ink);
  font-family: 'IBM Plex Mono', monospace;
  font-variant-numeric: tabular-nums;
  font-weight: 500;
}

.npc-cbar {
  height: 12px;
  border-radius: 6px;
  margin-top: 8px;
  border: 1px solid var(--npc-line);
}
.npc-cbar-l {
  display: flex;
  justify-content: space-between;
  color: var(--npc-muted);
  font-size: 0.75rem;
  margin-top: 4px;
}
.npc-dl-gap { height: 12px; }
[data-testid="stDataFrame"] { font-variant-numeric: tabular-nums; }
[data-testid="stImage"] img { border: 1px solid var(--npc-line); border-radius: 8px; }
</style>
"""

LIGHT_CSS = """
<style>
:root {
  --npc-bg: #F8F9FB;
  --npc-surface: #FFFFFF;
  --npc-surface-2: #F1F3F7;
  --npc-ink: #14171F;
  --npc-muted: #525A6B;
  --npc-line: #DDE2EC;
  --npc-accent: #5B4DA8;
  --npc-accent-ink: #5B4DA8;
  --npc-pos: #B42318;
  --npc-pos-bg: #FEF3F2;
  --npc-neg: #067647;
  --npc-neg-bg: #ECFDF3;
  --npc-warn: #B54708;
  --npc-warn-bg: #FFFAEB;
  --npc-track: #E5E9F2;
  color-scheme: light;
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: var(--npc-bg) !important; }
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-testid="stMarkdownContainer"] *, [data-testid="stWidgetLabel"] *,
[data-testid="stCheckbox"] label *, [data-testid="stRadio"] label *, [data-testid="stExpander"] summary *,
[data-testid="stFileUploader"] span, [data-testid="stFileUploaderFileName"],
[data-testid="stSliderThumbValue"], [data-testid="stNumberInput"] input { color: var(--npc-ink) !important; }
[data-testid="stCaptionContainer"] *, [data-testid="stFileUploader"] small,
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"],
.npc-hint, .npc-subtitle, .npc-k, .npc-scale, .npc-cbar-l, .npc-step .d, .npc-chip,
.npc-kpi-label, .npc-ruo-badge, .npc-inline-badge { color: var(--npc-muted) !important; }
.npc-kpi-val.pos, .npc-badge.pos { color: var(--npc-pos) !important; }
.npc-kpi-val.neg, .npc-badge.neg { color: var(--npc-neg) !important; }
.npc-badge.borderline { color: var(--npc-warn) !important; }
.npc-badge.dual { color: var(--npc-accent-ink) !important; }
.npc-step .n { color: #FFFFFF !important; }
[data-testid="stVerticalBlockBorderWrapper"] {
  border-color: var(--npc-line) !important;
  background: var(--npc-surface) !important;
}
[data-testid="stExpander"] details {
  border-color: var(--npc-line) !important;
  background: var(--npc-surface) !important;
}
[data-testid="stFileUploaderDropzone"] {
  background: var(--npc-surface-2) !important;
  border-color: var(--npc-line) !important;
}
[data-testid="stFileUploaderDropzone"] button, button[kind="secondary"] {
  background: var(--npc-surface) !important;
  border-color: var(--npc-line) !important;
  color: var(--npc-ink) !important;
}
button[kind="primary"] {
  background: var(--npc-accent) !important;
  border-color: var(--npc-accent) !important;
  color: #FFFFFF !important;
}
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div,
[data-testid="stNumberInput"] input, [data-testid="stNumberInput"] button {
  background: var(--npc-surface) !important;
  border-color: var(--npc-line) !important;
  color: var(--npc-ink) !important;
}
[data-baseweb="popover"] *, [data-baseweb="tooltip"] * {
  background: var(--npc-surface) !important;
  color: var(--npc-ink) !important;
}
[data-testid="stAlert"] { background: var(--npc-surface) !important; }
</style>
"""


def _brand_mark_svg() -> str:
    """Adaptive inline SVG sagittal MRI reticle mark derived from img/banner.svg."""
    return (
        '<svg class="npc-mark" viewBox="0 0 240 220" fill="none" xmlns="http://www.w3.org/2000/svg" '
        'aria-hidden="true">'
        '<defs><clipPath id="npc-head"><path d="M74 196 C66 166 42 146 44 106 C46 58 82 26 124 28 '
        'C166 30 190 64 188 100 L192 116 L206 138 L192 145 L194 158 L187 168 '
        'C182 180 168 182 154 180 L152 196 Z"/></clipPath></defs>'
        '<g clip-path="url(#npc-head)" stroke="var(--npc-muted)" stroke-width="2" stroke-dasharray="4 6">'
        '<line x1="30" y1="52" x2="210" y2="52"/>'
        '<line x1="30" y1="76" x2="210" y2="76"/>'
        '<line x1="30" y1="100" x2="210" y2="100"/>'
        '<line x1="30" y1="152" x2="210" y2="152"/>'
        '<line x1="30" y1="176" x2="210" y2="176"/>'
        '</g>'
        '<path d="M74 196 C66 166 42 146 44 106 C46 58 82 26 124 28 C166 30 190 64 188 100 '
        'L192 116 L206 138 L192 145 L194 158 L187 168 C182 180 168 182 154 180 L152 196" '
        'stroke="currentColor" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M104 150 C112 132 132 118 160 120" stroke="var(--npc-muted)" stroke-width="3" '
        'stroke-linecap="round"/>'
        '<line x1="18" y1="126" x2="214" y2="126" stroke="var(--npc-accent-ink)" stroke-width="3" '
        'stroke-linecap="round"/>'
        '<circle cx="150" cy="126" r="16" fill="var(--npc-accent)" fill-opacity="0.25"/>'
        '<circle cx="150" cy="126" r="7" fill="var(--npc-accent-ink)"/>'
        '<g stroke="var(--npc-accent-ink)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M124 110 V100 H134"/><path d="M166 100 H176 V110"/>'
        '<path d="M124 142 V152 H134"/><path d="M166 152 H176 V142"/>'
        '</g></svg>'
    )


# ============================================================================================================
# Safety, sanitization, caching, and pure helpers
# ============================================================================================================
def _safe_filename(name: str, fallback: str = "case") -> str:
    """Sanitize a case identifier or label for safe download filenames and ZIP members."""
    cleaned = str(name or "").replace("\x00", "").replace("/", "_").replace("\\", "_")
    cleaned = cleaned.replace("..", "_")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return cleaned[:100] if cleaned else fallback


def _lesion_volume_cm3(seg_image) -> Optional[float]:
    """Compute physical tumour mask volume in cm³ from SimpleITK ``segmentation_image``."""
    if seg_image is None:
        return None
    try:
        import SimpleITK as sitk

        arr = sitk.GetArrayViewFromImage(seg_image)
        n_voxels = int(np.count_nonzero(arr > 0))
        if n_voxels == 0:
            return 0.0
        sx, sy, sz = (float(s) for s in seg_image.GetSpacing()[:3])
        return (n_voxels * sx * sy * sz) / 1000.0
    except Exception:
        return None


@st.cache_data(show_spinner=False, max_entries=8)
def _report_pdf(rid: str, case_id: str, _res) -> bytes:
    """Generate the PDF report for one case and return its bytes. ``_res`` is excluded from the cache hash."""
    del rid, case_id
    from utils.report_gen import generate_report

    with tempfile.TemporaryDirectory(prefix="npc_report_") as tmp:
        out = Path(tmp) / "report.pdf"
        generate_report(_res, out)
        return out.read_bytes()


@st.cache_resource(show_spinner=False)
def _jet_lut() -> np.ndarray:
    """(256, 3) RGB uint8 JET table, taken from the results viewer's own ``apply_jet_colormap``."""
    return apply_jet_colormap(np.arange(256, dtype=np.uint8)[None, :], with_alpha=False)[0]


@st.cache_data(show_spinner=False, max_entries=64)
def _window(input_hash: str, _vol: np.ndarray, pct: tuple) -> tuple:
    """Compute intensity window bounds with a safe fallback when percentiles collapse."""
    del input_hash
    lo, hi = (float(v) for v in np.percentile(_vol, pct))
    if hi <= lo:
        vmin, vmax = float(np.min(_vol)), float(np.max(_vol))
        if vmax > vmin:
            return vmin, vmax
        return lo, lo + 1.0
    return lo, hi


@st.cache_resource(show_spinner=False, max_entries=8)
def _attention_norm(input_hash: str, _attn: np.ndarray, mode: str, layer: int) -> np.ndarray:
    """Layers -> one (H, W, S) map, min-max scaled to [0, 1] over this case. Same for every case, any score."""
    del input_hash
    amap = reduce_attention(_attn, {"mean": "mean", "max": "max", "single layer": "head"}[mode], layer)
    lo, hi = float(amap.min()), float(amap.max())
    return ((amap - lo) / (hi - lo)).astype(np.float32) if hi > lo else np.zeros(amap.shape, np.float32)


def _outline(seg2d: np.ndarray, scale: int):
    """RGBA contour of a 2-D binary mask drawn at ``scale`` x resolution (smooth edges), or None if empty."""
    if not seg2d.any():
        return None
    mask = seg2d.astype(np.float32)
    if scale != 1:
        mask = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    return draw_contour((mask > 0.5).astype(np.uint8), width=OUTLINE_WIDTH[scale], alpha=1.0)


def _compose_slice(res, norm, k: int, win: tuple, thr: tuple, alpha: float, overlay: bool, outline: bool,
                   scale: int, label: str = "") -> np.ndarray:
    """One axial slice as RGB uint8: windowed MRI, optional JET attention overlay, optional tumour outline."""
    lo, hi = win
    bg = axial_view(res.volume, k)
    base = np.clip((bg - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    rgb = np.repeat(base[..., None], 3, axis=2)
    if scale != 1:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if overlay:
        t = np.clip((axial_view(norm, k) - thr[0] / 255.0) / ((thr[1] - thr[0]) / 255.0 + 1e-8), 0, 1)
        if scale != 1:
            t = cv2.resize(t, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        colour = _jet_lut()[np.round(t * 255).astype(np.uint8)].astype(np.float32)
        w = (t * alpha)[..., None]
        rgb = (rgb.astype(np.float32) * (1.0 - w) + colour * w).astype(np.uint8)
    if outline and res.segmentation is not None:
        contour = _outline(axial_view(res.segmentation, k), scale)
        if contour is not None:
            m = contour[..., 3] > 0
            rgb[m] = contour[m, :3]
    if label:
        cv2.putText(rgb, label, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return rgb


def _jpeg(rgb: np.ndarray) -> bytes:
    """Encode RGB uint8 as JPEG 4:4:4 q95 (no chroma smearing of 1-2 px outlines)."""
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb)).save(buf, format="JPEG", quality=95, subsampling=0)
    return buf.getvalue()


@st.cache_data(show_spinner=False, max_entries=256)
def _slice_img(input_hash: str, _res, _norm, k: int, win: tuple, outline: bool, scale: int,
               overlay: bool, mode: str, layer: int, thr: tuple, alpha: float) -> bytes:
    del input_hash, mode, layer
    return _jpeg(_compose_slice(_res, _norm, k, win, thr, alpha, overlay, outline, scale))


@st.cache_data(show_spinner=False, max_entries=16)
def _grid_img(input_hash: str, _res, _norm, win: tuple, outline: bool, overlay: bool,
              mode: str, layer: int, thr: tuple, alpha: float) -> bytes:
    del input_hash, mode, layer
    n, pad = _res.volume.shape[-1], 2
    tiles = [np.pad(_compose_slice(_res, _norm, k, win, thr, alpha, overlay, outline, 1, label=str(k)),
                    ((pad, pad), (pad, pad), (0, 0))) for k in range(n)]
    rows = math.ceil(n / GRID_COLS)
    tiles += [np.zeros_like(tiles[0])] * (rows * GRID_COLS - n)
    grid = np.concatenate([np.concatenate(tiles[r * GRID_COLS:(r + 1) * GRID_COLS], axis=1) for r in range(rows)])
    return _jpeg(grid)


# ============================================================================================================
# Page formatting helpers
# ============================================================================================================
def _fmt_prob(p: float) -> str:
    if p >= 0.9995:
        return ">99.9%"
    if p < 0.0005:
        return "<0.1%"
    return f"{p:.1%}"


def _fmt_study_date(raw: str) -> str:
    s = (raw or "").strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    return s


def _result_card(res) -> str:
    chips: List[Tuple[str, str]] = [
        ("Case", str(res.case_id)),
        ("Input", str(res.input_kind)),
        ("Normalised", "yes" if res.normalized else "no"),
    ]
    vol_cm3 = _lesion_volume_cm3(getattr(res, "segmentation_image", None))
    if vol_cm3 is not None:
        chips.append(("Lesion volume", f"{vol_cm3:.2f} cm³"))
    tags = getattr(res, "dicom_tags", None) or {}
    if res.input_kind == "dicom" and tags.get("PatientID"):
        chips.append(("Patient ID", str(tags["PatientID"])))
    if tags.get("StudyDate"):
        chips.append(("Study date", _fmt_study_date(str(tags["StudyDate"]))))
    chips.extend([("Device", str(res.device)), ("Time", f"{res.elapsed_s:.1f} s")])

    chip_html = "".join(
        f'<span class="npc-chip">{html.escape(k)} <b>{html.escape(str(v))}</b></span>'
        for k, v in chips
    )
    badges = [f'<span class="npc-badge {"pos" if res.decision else "neg"}">{html.escape(res.label)}</span>']
    if 0.40 <= res.score < 0.60:
        badges.append('<span class="npc-badge borderline">Borderline (40–60%)</span>')
    if getattr(res, "dual_crop", False):
        badges.append('<span class="npc-badge dual">Dual-crop</span>')

    return (
        '<div class="npc-card"><div class="npc-card-head"><div>'
        '<div class="npc-k">Malignancy probability</div>'
        f'<div class="npc-prob">{html.escape(_fmt_prob(res.score))}</div></div>'
        f'<div class="npc-badges">{"".join(badges)}</div></div>'
        '<div class="npc-gauge"><div class="zone-borderline" title="Borderline zone (40–60%)"></div>'
        f'<div class="fill" style="width:{max(res.score, 0.004) * 100:.2f}%"></div>'
        '<div class="mark" style="left:50%"></div></div>'
        '<div class="npc-scale"><span>0%</span><span>40–60% borderline · 50% threshold</span><span>100%</span></div>'
        f'<div class="npc-meta">{chip_html}</div></div>'
    )


def _colour_bar(thr: tuple) -> str:
    lut = _jet_lut()
    stops = ", ".join("rgb({},{},{}) {:.0f}%".format(*lut[int(i / 8 * 255)], i / 8 * 100) for i in range(9))
    return (
        f'<div class="npc-cbar" style="background:linear-gradient(90deg,{stops})"></div>'
        f'<div class="npc-cbar-l"><span>low (&le;{thr[0] / 255:.0%} of case max, transparent)</span>'
        f'<span>high (&ge;{thr[1] / 255:.0%}, saturated)</span></div>'
    )


def _footer() -> None:
    st.caption("Research use only; not a clinical device. Scores and attention maps support, and do not replace, "
               "radiologist review.")


# ============================================================================================================
# Upload & server path handling
# ============================================================================================================
def _save_uploads(files) -> Tuple[List[str], Path]:
    tmp = Path(tempfile.mkdtemp(prefix="npc_up_"))
    out: List[str] = []
    try:
        for i, f in enumerate(files):
            parts = [x for x in (f.name or "").replace("\\", "/").split("/") if x not in ("", ".", "..")]
            if len(parts) > 1:
                p = tmp.joinpath("folder", *parts)
            else:
                p = tmp / str(i) / (parts[0] if parts else f"file{i}")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(f.getbuffer())
            out.append(str(p))
        return out, tmp
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _series_label(s) -> str:
    label = f"{s.description or '(no description)'} · {s.n_files} files"
    return f"{label} (T2w-fs)" if s.is_t2w_fs else label


def _analyse_paths(paths: List[str]) -> dict:
    """Classify the input with ``detect_input``, list its DICOM series, and count the files by kind."""
    res = {"kind": None, "series": [], "error": None, "summary": None}
    scan_dir = Path(tempfile.mkdtemp(prefix="npc_scan_"))
    res["scan_dir"] = scan_dir
    try:
        kind, files = detect_input(paths, scan_dir / "expand")
        res["kind"] = kind
        if kind == "dicom":
            res["series"] = list_dicom_series(files, scan_dir / "series")
    except InputError as exc:
        res["error"] = str(exc)
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"
    res["summary"] = detect_input_summary([Path(p) for p in paths], series=res["series"])
    return res


def _prune_scan_dirs(scan: Optional[dict]) -> None:
    """Delete temp directories owned by a superseded or cleared scan immediately."""
    if not scan:
        return
    cleanup = st.session_state.get("cleanup")
    for field in ("up_dir", "scan_dir"):
        d = scan.get(field)
        if isinstance(d, Path):
            if cleanup is not None and d in cleanup.dirs:
                cleanup.dirs.remove(d)
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)


def _clear_case_state(clear_scan: bool = True) -> None:
    """Clear inference outcomes, errors, download readiness flags, and optionally the active scan."""
    for key in ("outcomes", "error", "run_id", "nifti_ready", "report_ready", "zip_ready"):
        st.session_state.pop(key, None)
    if clear_scan:
        _prune_scan_dirs(st.session_state.pop("scan", None))


def _scan_uploads(files) -> dict:
    """Save uploads once per distinct file set and list DICOM series. Prunes superseded temp dirs."""
    key = ("upload",) + tuple((f.name, f.size) for f in files)
    cached = st.session_state.get("scan")
    if cached and cached["key"] == key:
        return cached
    _prune_scan_dirs(cached)
    _clear_case_state(clear_scan=False)
    with st.spinner("Scanning uploads..."):
        paths, up_dir = _save_uploads(files)
        scan = {"key": key, "paths": paths, "up_dir": up_dir, **_analyse_paths(paths)}
    st.session_state["scan"] = scan
    st.session_state["cleanup"].dirs.extend([up_dir] + ([scan["scan_dir"]] if "scan_dir" in scan else []))
    return scan


def _resolve_server_path(raw: str) -> Tuple[List[str], Optional[str]]:
    """Files under the server-side path ``raw`` as ``(paths, error)``.

    Only enabled when ``NPC_UPLOAD_ROOT`` is set. Rejects NUL bytes, control characters, paths outside
    ``NPC_UPLOAD_ROOT``, and symlinks pointing outside that root.
    """
    root_env = os.environ.get("NPC_UPLOAD_ROOT")
    if not root_env:
        return [], "Server-side paths are disabled: set the NPC_UPLOAD_ROOT environment variable on the server."
    if not raw or not raw.strip():
        return [], "Server path cannot be empty."
    if "\x00" in raw or any(ord(c) < 32 or ord(c) == 127 for c in raw):
        return [], "Invalid path: control characters are not allowed."
    try:
        root = Path(root_env).resolve()
        p = Path(raw).resolve()
    except (ValueError, OSError) as exc:
        return [], f"Invalid path: {exc}"
    if not p.is_relative_to(root):
        return [], f"Path must be inside {root}."
    if not p.exists():
        return [], f"Path not found: {p}"
    candidates = sorted(q for q in p.rglob("*") if q.is_file() and not q.name.startswith(".")) if p.is_dir() else [p]
    files = []
    for q in candidates:
        try:
            target = q.resolve()
        except OSError as exc:
            return [], f"Cannot resolve '{q.name}': {exc}"
        if not target.is_relative_to(root):
            return [], f"'{q.name}' is a link that points outside {root}."
        files.append(str(target))
    if not files:
        return [], "The folder contains no files."
    return files, None


def _scan_server_files(files: List[str]) -> dict:
    """Series listing + summary for server-side files (read in place). Prunes superseded scan dirs."""
    key = ("server",) + tuple(files)
    cached = st.session_state.get("scan")
    if cached and cached["key"] == key:
        return cached
    _prune_scan_dirs(cached)
    _clear_case_state(clear_scan=False)
    with st.spinner("Scanning server folder..."):
        scan = {"key": key, "paths": files, **_analyse_paths(files)}
    st.session_state["scan"] = scan
    if "scan_dir" in scan:
        st.session_state["cleanup"].dirs.append(scan["scan_dir"])
    return scan


def _summary_text(s: dict) -> str:
    """One-line description of what was detected in the uploads."""
    parts = []
    for field, singular, plural in (
        ("nifti", "NIfTI file", "NIfTI files"),
        ("dicom", "DICOM file", "DICOM files"),
        ("zip", "zip archive", "zip archives"),
        ("other", "unrecognised file", "unrecognised files"),
    ):
        if s[field]:
            parts.append(f"{s[field]} {singular if s[field] == 1 else plural}")
    text = "Detected: " + ", ".join(parts)
    if s["series"]:
        text += f" in {s['series']} series" if s["dicom"] else f" containing {s['series']} DICOM series"
    return text


# ============================================================================================================
# Lazy export helpers
# ============================================================================================================
@st.cache_data(show_spinner=False, max_entries=8)
def _seg_nifti(input_hash: str, _res) -> bytes:
    """Segmentation NIfTI in the original input grid, as bytes for st.download_button."""
    del input_hash
    with tempfile.TemporaryDirectory(prefix="npc_seg_") as tmp:
        out = Path(tmp) / "segmentation.nii.gz"
        return export_segmentation(_res, out).read_bytes()


@st.cache_data(show_spinner=False, max_entries=4)
def _segs_zip(run_id: str, _outcomes: list[CaseOutcome]) -> bytes:
    """All segmentations of a batch in one ZIP; member names are unique and sanitized."""
    del run_id
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory(prefix="npc_segzip_") as d, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, oc in enumerate(_outcomes):
            if oc.result is not None and oc.result.segmentation_image is not None:
                safe_id = _safe_filename(oc.result.case_id)
                p = export_segmentation(oc.result, Path(d) / f"{i + 1:02d}_{safe_id}_segmentation.nii.gz")
                zf.write(p, arcname=p.name)
    return buf.getvalue()


def _batch_csv(outcomes: List[CaseOutcome]) -> bytes:
    """Serialize batch outcomes into a CSV summary for export."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["index", "file", "case_id", "p_malignant_pct", "decision", "lesion_volume_cm3",
                     "input_kind", "normalized", "dual_crop", "status", "error"])
    for i, oc in enumerate(outcomes, start=1):
        r = oc.result
        if r is not None:
            vol = _lesion_volume_cm3(getattr(r, "segmentation_image", None))
            writer.writerow([
                i, oc.name, r.case_id, f"{r.score * 100:.1f}", r.label,
                f"{vol:.2f}" if vol is not None else "",
                r.input_kind, "yes" if r.normalized else "no",
                "yes" if getattr(r, "dual_crop", False) else "no",
                "ok", "",
            ])
        else:
            writer.writerow([i, oc.name, "", "", "", "", "", "", "", "failed", oc.error or ""])
    return buf.getvalue().encode("utf-8")


class SessionCleanup:
    """Removes temporary directories when the Streamlit session object is garbage collected."""

    def __init__(self, dirs: List[Path]):
        self.dirs = dirs

    def __del__(self):
        for d in self.dirs:
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)


def _flip_theme() -> None:
    new_theme = "light" if st.session_state["theme"] == "dark" else "dark"
    st.session_state["theme"] = new_theme
    if new_theme == "light":
        st.query_params["theme"] = "light"
    else:
        st.query_params.pop("theme", None)


# ============================================================================================================
# Viewer (PACS client-memory component + legacy static fallback)
# ============================================================================================================
def _render_legacy_viewer(res, rid: str) -> None:
    """Legacy server-rendered slice/grid viewer used only if the PACS series server is unavailable."""
    vol, attn, seg = res.volume, res.attention, res.segmentation
    n_slices, n_layers = vol.shape[-1], attn.shape[0]
    seg_slices = np.flatnonzero(seg.any(axis=(0, 1))) if seg is not None else np.array([], dtype=int)
    default_k = int(np.argmax(seg.sum(axis=(0, 1)))) if len(seg_slices) else n_slices // 2

    view_col, ctrl_col = st.columns([3, 1], gap="large")
    with ctrl_col:
        with st.container(border=True):
            st.markdown("**Attention overlay**")
            show_attn = st.checkbox("Show attention overlay", value=True)
            mode = st.radio("Attention layers", ["mean", "max", "single layer"], horizontal=True)
            layer = int(st.number_input("Layer", 0, n_layers - 1, n_layers - 1, disabled=(mode != "single layer")))
            thr = st.slider(
                "Attention threshold (0-255)", 0, 255, (40, 255),
                help="0-255 = 0-100% of this case's maximum attention, over all slices. Below the lower value "
                     "is transparent; the colour reaches full red at the upper value.",
            )
            alpha = st.slider("Attention opacity", 0.0, 1.0, 0.5, 0.05)
            st.markdown("**Tumour outline**")
            show_seg = st.checkbox("Show tumour outline", value=bool(len(seg_slices)), disabled=not len(seg_slices))
            if seg is None:
                st.caption("No segmentation was produced for this run (no localisation model).")
            elif not len(seg_slices):
                st.caption("The localisation model found no tumour (empty segmentation): nothing to outline.")
            else:
                st.caption(f"Tumour located on slices {seg_slices[0]}-{seg_slices[-1]}.")
            st.markdown("**Image**")
            win_pct = st.slider("Image window (percentile)", 0, 99, (25, 99))
        st.caption("Attention is scaled per case (min-max) and mapped blue to red. Colours show where the model looked "
                   "within this case, not an absolute strength, and never depend on the score.")

    try:
        win = _window(rid, vol, tuple(win_pct))
        norm = _attention_norm(rid, attn, mode, layer)
        attn_key = dict(mode=mode, layer=layer, thr=tuple(thr), alpha=float(alpha))
        with view_col:
            view = st.radio("View", ["Single slice", "All slices (grid)"], horizontal=True)
            if view == "Single slice":
                k = st.slider("Slice", 0, n_slices - 1, default_k, key=f"slice_{rid}")
                if len(seg_slices) and show_seg and k not in seg_slices:
                    st.caption(f"No tumour outline on slice {k} (tumour on slices {seg_slices[0]}-{seg_slices[-1]}).")
                left, right = st.columns(2)
                plain = _slice_img(rid, res, None, k, win, bool(show_seg), 2, False, "", 0, (0, 0), 0.0)
                left.image(plain, caption=f"Slice {k}", use_container_width=True)
                if show_attn:
                    over = _slice_img(rid, res, norm, k, win, bool(show_seg), 2, True, **attn_key)
                    right.image(over, caption=f"Self-attention overlay ({mode})", use_container_width=True)
                    right.markdown(_colour_bar(thr), unsafe_allow_html=True)
                else:
                    right.caption("Attention overlay is switched off.")
            else:
                grid = _grid_img(rid, res, norm if show_attn else None, win, bool(show_seg), bool(show_attn), **attn_key)
                st.image(grid, caption=f"All {n_slices} slices", use_container_width=True)
                if show_attn:
                    st.markdown(_colour_bar(thr), unsafe_allow_html=True)
    except ValueError as exc:
        st.error(f"Cannot render: {exc}")


@st.fragment
def render_viewer(res, rid: str) -> None:
    """Render the PACS client-memory volume & self-attention viewer (with legacy fallback)."""
    st.markdown('<div class="npc-section">Self-attention viewer</div>', unsafe_allow_html=True)
    if register_pacs_case is not None and render_pacs_viewer is not None:
        manifest = register_pacs_case(rid, res)
        render_pacs_viewer(
            manifest,
            theme=st.session_state.get("theme", "dark"),
            key=f"pacs_{rid}",
        )
        return
    _render_legacy_viewer(res, rid)


# ============================================================================================================
# Main Streamlit page
# ============================================================================================================
def _render_header(has_outcomes: bool) -> None:
    is_dark = st.session_state["theme"] == "dark"
    head_col, util_col = st.columns([8, 4], vertical_alignment="center")
    with head_col:
        st.markdown(
            f'<div class="npc-header">{_brand_mark_svg()}<div>'
            '<div class="npc-title-row"><h1 class="npc-title">NPC Detection Pipeline</h1>'
            '<span class="npc-ruo-badge">Research use only</span></div>'
            '<p class="npc-subtitle">AI screening for nasopharyngeal carcinoma on T2w-fs MRI</p>'
            '</div></div>',
            unsafe_allow_html=True,
        )
    with util_col:
        u1, u2 = st.columns(2, gap="small")
        with u1:
            st.button(
                "Light" if is_dark else "Dark",
                icon=":material/light_mode:" if is_dark else ":material/dark_mode:",
                on_click=_flip_theme,
                key="theme_btn",
                use_container_width=True,
                help="Switch between dark PACS and light display themes.",
            )
        with u2:
            with st.popover("Clear caches", icon=":material/delete_sweep:", use_container_width=True):
                st.caption("Clear model, preprocessing, and render caches and reset shown results.")
                if st.button("Confirm clear", type="primary", key="confirm_clear_cache_btn", use_container_width=True):
                    st.cache_data.clear()
                    st.cache_resource.clear()
                    clear_all_caches()
                    if clear_pacs_store is not None:
                        clear_pacs_store()
                    n_removed = cleanup_temp_dirs()
                    _clear_case_state(clear_scan=True)
                    st.session_state["cleanup"].dirs.clear()
                    st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
                    st.session_state["pending_toast"] = f"All caches cleared ({n_removed} temp dir(s) removed)."
                    st.rerun()

    if not has_outcomes:
        steps = "".join(
            f'<div class="npc-step"><span class="n">{n}</span><span class="t">{t}</span>'
            f'<span class="d">{d}</span></div>'
            for n, t, d in STEPS
        )
        st.markdown(f'<p class="npc-intro">{html.escape(INTRO)}</p><div class="npc-steps">{steps}</div>',
                    unsafe_allow_html=True)


def _render_batch_panel(outcomes: List[CaseOutcome], run_id: str) -> int:
    n_total = len(outcomes)
    n_pos = sum(1 for oc in outcomes if oc.result is not None and oc.result.decision)
    n_neg = sum(1 for oc in outcomes if oc.result is not None and not oc.result.decision)
    n_err = sum(1 for oc in outcomes if oc.result is None)

    st.markdown(
        '<div class="npc-kpi-grid">'
        f'<div class="npc-kpi"><div class="npc-kpi-label">Total cases</div><div class="npc-kpi-val">{n_total}</div></div>'
        f'<div class="npc-kpi"><div class="npc-kpi-label">Suspicious</div><div class="npc-kpi-val pos">{n_pos}</div></div>'
        f'<div class="npc-kpi"><div class="npc-kpi-label">Not suspicious</div><div class="npc-kpi-val neg">{n_neg}</div></div>'
        f'<div class="npc-kpi"><div class="npc-kpi-label">Skipped / Failed</div><div class="npc-kpi-val">{n_err}</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    idx_key = f"case_idx_{run_id}"
    if idx_key not in st.session_state:
        st.session_state[idx_key] = 0

    rows = [
        {
            "#": i + 1,
            "File": oc.name,
            "Case": oc.result.case_id if oc.result else "",
            "P(malignant)": oc.result.score * 100.0 if oc.result else None,
            "Decision": oc.result.label if oc.result else "",
            "Status": "ok" if oc.result else oc.error,
        }
        for i, oc in enumerate(outcomes)
    ]

    table_col, export_col = st.columns([5, 1], vertical_alignment="top")
    with export_col:
        st.download_button(
            "Export CSV",
            data=_batch_csv(outcomes),
            file_name=f"batch_results_{run_id[:8]}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with table_col:
        event = st.dataframe(
            rows,
            hide_index=True,
            use_container_width=True,
            on_select="rerun",
            selection_mode="single-row",
            key=f"batch_df_{run_id}",
            column_config={"P(malignant)": st.column_config.NumberColumn(format="%.1f%%")},
        )
    df_rows = event.selection.rows if event and hasattr(event, "selection") else []
    prev_df_key = f"prev_df_sel_{run_id}"
    if df_rows and df_rows[0] != st.session_state.get(prev_df_key):
        st.session_state[prev_df_key] = df_rows[0]
        if df_rows[0] != st.session_state[idx_key]:
            st.session_state[idx_key] = df_rows[0]
            st.rerun()
    elif not df_rows:
        st.session_state[prev_df_key] = None

    labels = {i: f"{i + 1}. {oc.name}" + ("" if oc.result else " (failed)") for i, oc in enumerate(outcomes)}
    nav_prev, nav_sel, nav_next = st.columns([1, 5, 1], vertical_alignment="bottom")
    with nav_prev:
        if st.button("Prev", key=f"prev_{run_id}", use_container_width=True):
            st.session_state[idx_key] = (st.session_state[idx_key] - 1) % n_total
            st.rerun()
    with nav_next:
        if st.button("Next", key=f"next_{run_id}", use_container_width=True):
            st.session_state[idx_key] = (st.session_state[idx_key] + 1) % n_total
            st.rerun()
    with nav_sel:
        sel = st.selectbox(
            "Selected case",
            options=list(labels),
            format_func=labels.get,
            key=idx_key,
        )
    return int(sel)


def _render_downloads(outcomes: List[CaseOutcome], res, rid: str, run_id: str) -> None:
    show_case_dl = res.segmentation_image is not None
    show_zip = len(outcomes) > 1 and any(o.result is not None and o.result.segmentation_image is not None for o in outcomes)

    specs: List[str] = []
    if show_case_dl:
        specs.append("nifti")
    specs.append("report")
    if show_zip:
        specs.append("zip")

    cols = st.columns([2] * len(specs) + [max(1, 7 - 2 * len(specs))], gap="small")
    safe_case = _safe_filename(res.case_id)
    nifti_ready = st.session_state.setdefault("nifti_ready", set())
    report_ready = st.session_state.setdefault("report_ready", set())
    zip_ready = st.session_state.setdefault("zip_ready", set())
    report_key = f"{rid}:{res.case_id}"

    for col, kind in zip(cols, specs):
        with col:
            if kind == "nifti":
                if rid in nifti_ready:
                    try:
                        with st.spinner("Preparing segmentation NIfTI..."):
                            seg_bytes = _seg_nifti(rid, res)
                        st.download_button(
                            "Download segmentation (NIfTI)",
                            data=seg_bytes,
                            file_name=f"{safe_case}_segmentation.nii.gz",
                            mime="application/gzip",
                            use_container_width=True,
                        )
                    except Exception as exc:
                        nifti_ready.discard(rid)
                        st.error(f"Failed to export segmentation NIfTI: {exc}")
                elif st.button("Prepare segmentation (NIfTI)", key=f"prep_nifti_{rid}", use_container_width=True):
                    nifti_ready.add(rid)
                    st.rerun()
            elif kind == "report":
                if report_key in report_ready:
                    try:
                        with st.spinner("Generating report..."):
                            report_bytes = _report_pdf(rid, res.case_id, res)
                        st.download_button(
                            "Download Report (PDF)",
                            data=report_bytes,
                            file_name=f"{safe_case}_report.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                        )
                    except Exception as exc:
                        report_ready.discard(report_key)
                        st.error(f"Failed to generate PDF report: {exc}")
                elif st.button("Generate report (PDF)", key=f"prep_pdf_{report_key}", use_container_width=True):
                    report_ready.add(report_key)
                    st.rerun()
            elif kind == "zip":
                if run_id in zip_ready:
                    try:
                        with st.spinner("Building segmentation archive..."):
                            zip_bytes = _segs_zip(run_id, outcomes)
                        st.download_button(
                            "Download all segmentations (ZIP)",
                            data=zip_bytes,
                            file_name=f"segmentations_{run_id[:8]}.zip",
                            mime="application/zip",
                            use_container_width=True,
                        )
                    except Exception as exc:
                        zip_ready.discard(run_id)
                        st.error(f"Failed to build segmentation ZIP: {exc}")
                elif st.button("Prepare all cases (ZIP)", key=f"prep_zip_{run_id}", use_container_width=True):
                    zip_ready.add(run_id)
                    st.rerun()


def main() -> None:
    st.set_page_config(page_title="NPC Detection Pipeline", layout="wide", initial_sidebar_state="collapsed")

    if "cleanup" not in st.session_state:
        st.session_state["cleanup"] = SessionCleanup([])

    if "theme" not in st.session_state:
        st.session_state["theme"] = "light" if st.query_params.get("theme") == "light" else "dark"

    st.markdown(BASE_CSS + (LIGHT_CSS if st.session_state["theme"] == "light" else ""), unsafe_allow_html=True)

    if pending_toast := st.session_state.pop("pending_toast", None):
        st.toast(pending_toast)

    outcomes = st.session_state.get("outcomes")
    _render_header(has_outcomes=bool(outcomes))

    st.markdown('<div class="npc-section">Case</div>', unsafe_allow_html=True)
    upload_root = os.environ.get("NPC_UPLOAD_ROOT")

    if not st.session_state.get("running"):
        with st.container(border=True):
            source_options = ["Files", "Folder"] + (["Server path"] if upload_root else [])
            up_mode = st.radio("Input source", source_options, horizontal=True, label_visibility="collapsed")
            scan = {"key": None, "kind": None, "paths": [], "series": [], "error": None, "summary": None}

            if up_mode == "Server path":
                st.caption(f"Allowed root: `{Path(upload_root).resolve()}`")
                server_path = st.text_input(
                    "Server-side folder path",
                    placeholder=str(Path(upload_root).resolve() / "patient_001"),
                    help="Path to a folder or file inside NPC_UPLOAD_ROOT.",
                )
                if server_path.strip():
                    server_files, server_err = _resolve_server_path(server_path.strip())
                    if server_err:
                        scan["error"] = server_err
                        _clear_case_state(clear_scan=True)
                    else:
                        scan = _scan_server_files(server_files)
                else:
                    if st.session_state.get("scan") or st.session_state.get("outcomes") or st.session_state.get("error"):
                        _clear_case_state(clear_scan=True)
            else:
                folder_mode = up_mode == "Folder"
                if folder_mode and not _FOLDER_UPLOAD_OK:
                    st.warning(f"Your Streamlit version ({st.__version__}) does not support folder uploads. Please select "
                               "all files manually or upgrade Streamlit (>= 1.49.0).")
                nonce = st.session_state.get("uploader_nonce", 0)
                uploads = st.file_uploader(
                    "NIfTI (.nii/.nii.gz), DICOM series, or .zip archive",
                    accept_multiple_files="directory" if folder_mode and _FOLDER_UPLOAD_OK else True,
                    key=f"uploader_{up_mode}_{nonce}",
                )
                if uploads:
                    scan = _scan_uploads(uploads)
                else:
                    if st.session_state.get("scan") or st.session_state.get("outcomes") or st.session_state.get("error"):
                        _clear_case_state(clear_scan=True)

            if scan.get("kind") != "dicom" and (up_mode == "Files" or scan.get("kind") == "nifti"):
                st.markdown(
                    '<p class="npc-hint">Multiple NIfTI files are scored as separate cases (one result each).</p>',
                    unsafe_allow_html=True,
                )

            if scan["error"]:
                st.error(scan["error"])
            elif scan["summary"] and any(scan["summary"][k] for k in ("nifti", "dicom", "zip", "other")):
                st.info(_summary_text(scan["summary"]))

            series = scan["series"]
            all_series = include_non_t2w = False
            if len(series) > 1:
                if not any(s.is_t2w_fs for s in series):
                    st.warning("No series was identified as T2w-fs by description/protocol; the first series is "
                               "preselected. Please verify the selected series below.")
                all_series = st.checkbox(
                    "Score all T2w-fs series",
                    value=False,
                    help="Each T2w-fs series is scored as a separate case. Other sequences are skipped "
                         "unless you also tick the option below.",
                )
                if all_series and not all(s.is_t2w_fs for s in series):
                    include_non_t2w = st.checkbox(
                        "Also score series not identified as T2w-fs",
                        value=False,
                        help="The model is trained on T2w-fs images; scores for other sequences "
                             "are not meaningful and are flagged with a warning.",
                    )
            series_uid = None
            if not all_series and len(series) > 1:
                labels = {s.uid: _series_label(s) for s in series}
                default = next((i for i, s in enumerate(series) if s.is_t2w_fs), 0)
                series_uid = st.selectbox(
                    "DICOM series (choose the T2w-fs series)",
                    options=list(labels),
                    index=default,
                    format_func=labels.get,
                    key=f"series_uid_{abs(hash(scan['key']))}",
                )

            if scan.get("kind") == "dicom":
                st.markdown('<span class="npc-inline-badge">DICOM: auto-converted &amp; Nyul-normalised</span>',
                            unsafe_allow_html=True)
                normalize = True
            elif scan.get("kind") == "nifti":
                normalize = st.checkbox(
                    "NIfTI intensity normalisation",
                    value=st.session_state.get("norm_nifti", True),
                    key="norm_nifti",
                    help="Tick for raw scanner NIfTI volumes. Untick if the NIfTI is already Nyul-normalised.",
                )
            else:
                normalize = st.session_state.get("norm_nifti", True)

            opt_l, opt_r = st.columns([3, 1], vertical_alignment="bottom")
            with opt_l:
                with st.expander("Advanced"):
                    localize = st.checkbox(
                        "Run tumour segmentation (localisation)",
                        value=True,
                        help="Adds localisation runtime; unticked falls back to centre-cropping the volume instead "
                             "of a tumour-centred crop (no segmentation export or outline).",
                    )
                    dual_crop = st.checkbox(
                        "Run dual-crop inference",
                        value=False,
                        help="Runs two shifted half-patch passes (roughly 2x discriminator time) for finer "
                             "self-attention maps.",
                    )
            with opt_r:
                run = st.button(
                    "Run inference",
                    type="primary",
                    use_container_width=True,
                    key="run_btn",
                    disabled=not scan["paths"] or bool(scan["error"]),
                )

        if run and scan["paths"]:
            _clear_case_state(clear_scan=False)
            st.session_state["run_params"] = {
                "paths": scan["paths"],
                "normalize": normalize,
                "localize": localize,
                "dual_crop": dual_crop,
                "all_series": all_series,
                "include_non_t2w": include_non_t2w,
                "series_uid": series_uid,
            }
            st.session_state["running"] = True
            st.rerun()
    else:
        params = st.session_state.get("run_params", {})
        bar = st.progress(0.0, text="Starting")
        try:
            new_outcomes = run_inference_batch(
                params["paths"],
                normalize=params["normalize"],
                localize=params["localize"],
                rai_dual_crop_inference=params["dual_crop"],
                all_series=params["all_series"],
                include_non_t2w_fs=params["include_non_t2w"],
                with_attention=True,
                series_uid=params["series_uid"],
                progress=lambda frac, msg: bar.progress(min(frac, 1.0), text=msg),
            )
            st.session_state["outcomes"] = new_outcomes
            st.session_state["run_id"] = uuid.uuid4().hex
            st.session_state.pop("error", None)
        except (InputError, ModelUnavailableError) as exc:
            st.session_state.pop("outcomes", None)
            st.session_state["error"] = str(exc)
        except Exception as exc:
            st.session_state.pop("outcomes", None)
            st.session_state["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            st.session_state.pop("running", None)
            st.session_state.pop("run_params", None)
        bar.empty()
        st.rerun()

    if st.session_state.get("error"):
        st.error(st.session_state["error"])

    outcomes = st.session_state.get("outcomes")
    if not outcomes:
        if not st.session_state.get("error"):
            st.markdown('<p class="npc-hint">Results appear here after you run inference.</p>', unsafe_allow_html=True)
        _footer()
        st.stop()

    run_id = st.session_state["run_id"]
    st.markdown('<div class="npc-section">Result</div>', unsafe_allow_html=True)
    if len(outcomes) > 1:
        sel = _render_batch_panel(outcomes, run_id)
    else:
        sel = 0

    oc = outcomes[sel]
    if oc.result is None:
        st.error(oc.error)
        _footer()
        st.stop()

    res = oc.result
    rid = f"{res.input_hash}:dual={int(res.dual_crop)}:norm={res.normalized}:seg={res.segmentation is not None}"

    for w in res.warnings:
        st.warning(w)
    st.markdown(_result_card(res), unsafe_allow_html=True)
    st.markdown('<div class="npc-dl-gap"></div>', unsafe_allow_html=True)
    _render_downloads(outcomes, res, rid, run_id)

    with st.expander("Raw network outputs"):
        st.write(dict(zip(["fused logit", "rnn confidence", "rnn-only logit"], [round(v, 3) for v in res.raw_outputs])))

    render_viewer(res, rid)
    _footer()


if __name__ == "__main__":
    main()
