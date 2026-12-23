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
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from docs_page import render_docs_page  # noqa: E402

try:
    from pacs_series_server import clear_pacs_store, compute_attention_grid, register_pacs_case  # noqa: E402
except ImportError:
    clear_pacs_store = None
    compute_attention_grid = None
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
  --npc-cyan: #00E5FF;
  --npc-svg-grid: #2D3548;
  --npc-svg-card: #171B24;
  --npc-svg-card-alt: #1C212D;
  --npc-svg-accent-soft: #221E3A;
  --npc-svg-cyan-soft: #102B36;
  --npc-svg-warn-soft: #312611;
  --npc-svg-pos-soft: #341A20;
  --npc-svg-neg-soft: #122D24;
  --npc-svg-mri-bg: #1B212D;
  --npc-svg-mri-mid: #2C3548;
  --npc-svg-mri-hi: #4A556E;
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

.st-key-npc_header_bar {
  border-bottom: 1px solid var(--npc-line);
  padding-bottom: 16px;
  margin-bottom: 12px;
}
.st-key-npc_header_bar [data-testid="stHorizontalBlock"] {
  display: flex !important;
  flex-direction: row !important;
  flex-wrap: nowrap !important;
  align-items: center !important;
  justify-content: space-between !important;
  gap: 12px !important;
}
.st-key-npc_header_bar [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child {
  flex: 1 1 auto !important;
  width: auto !important;
  min-width: 0 !important;
}
.st-key-npc_header_bar [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {
  flex: 0 0 auto !important;
  width: auto !important;
  min-width: 0 !important;
}
.st-key-npc_header_bar [data-testid="stElementContainer"],
.st-key-npc_header_bar [data-testid="stMarkdownContainer"],
.st-key-npc_header_bar [data-testid="stVerticalBlock"]:not(.st-key-npc_header_actions) {
  margin-bottom: 0 !important;
  gap: 0 !important;
}

.npc-header {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 0;
  margin: 0;
  min-width: 0;
}
.npc-brand-text {
  display: flex;
  flex-direction: column;
  justify-content: center;
  min-width: 0;
}
.npc-mark {
  display: block;
  box-sizing: border-box;
  width: 48px;
  height: 48px;
  flex-shrink: 0;
  color: var(--npc-ink);
  background: var(--npc-surface);
  border: 1px solid var(--npc-line);
  border-radius: 10px;
  padding: 4px;
}
.npc-title-row {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
[data-testid="stMarkdownContainer"] .npc-title,
.npc-title {
  font-size: 1.45rem !important;
  font-weight: 600 !important;
  line-height: 1.2 !important;
  letter-spacing: -0.015em;
  color: var(--npc-ink) !important;
  margin: 0 !important;
  padding: 0 !important;
}
[data-testid="stMarkdownContainer"] .npc-subtitle,
.npc-subtitle {
  font-size: 0.875rem !important;
  font-weight: 400 !important;
  line-height: 1.35 !important;
  color: var(--npc-muted) !important;
  margin: 4px 0 0 0 !important;
  padding: 0 !important;
}
[data-testid="stMarkdownContainer"] .npc-ruo-badge,
.npc-ruo-badge {
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  border-radius: 6px;
  border: 1px solid var(--npc-line);
  background: var(--npc-surface);
  color: var(--npc-muted) !important;
  font-size: 0.72rem;
  font-weight: 500;
  line-height: 1.3;
  white-space: nowrap;
  flex-shrink: 0;
}

/* Header utility controls: matched right-aligned siblings */
.st-key-npc_header_bar .st-key-npc_header_actions {
  display: flex !important;
  flex-direction: row !important;
  flex-wrap: nowrap !important;
  align-items: center !important;
  justify-content: flex-end !important;
  gap: 8px !important;
  width: auto !important;
  margin: 0 !important;
}
.st-key-npc_header_actions > [data-testid="stElementContainer"],
.st-key-npc_header_actions > .st-key-clear_cache_action,
.st-key-clear_cache_action [data-testid="stElementContainer"],
.st-key-docs_btn [data-testid="stButton"],
.st-key-docs_btn [data-testid="stTooltipHoverTarget"],
.st-key-theme_btn [data-testid="stButton"],
.st-key-theme_btn [data-testid="stTooltipHoverTarget"],
.st-key-clear_cache_action [data-testid="stPopover"],
.st-key-clear_cache_action [data-testid="stTooltipHoverTarget"] {
  width: auto !important;
  flex: 0 0 auto !important;
}
.st-key-docs_btn button,
.st-key-theme_btn button,
.st-key-clear_cache_action [data-testid="stPopoverButton"] {
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  height: 36px !important;
  min-height: 36px !important;
  width: auto !important;
  padding: 0 12px !important;
  border-radius: 8px !important;
  background: var(--npc-surface) !important;
  border: 1px solid var(--npc-line) !important;
  color: var(--npc-ink) !important;
  font-size: 0.84rem !important;
  font-weight: 500 !important;
  line-height: 1 !important;
  white-space: nowrap !important;
  transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease !important;
}
.st-key-docs_btn button:hover,
.st-key-theme_btn button:hover,
.st-key-clear_cache_action [data-testid="stPopoverButton"]:hover {
  background: var(--npc-surface-2) !important;
  border-color: var(--npc-muted) !important;
  color: var(--npc-ink) !important;
}
.st-key-docs_btn button:focus-visible,
.st-key-theme_btn button:focus-visible,
.st-key-clear_cache_action [data-testid="stPopoverButton"]:focus-visible {
  outline: 2px solid var(--npc-accent-ink) !important;
  outline-offset: 2px !important;
  box-shadow: none !important;
}
.st-key-docs_btn button [data-testid="stMarkdownContainer"] *,
.st-key-docs_btn button [data-testid="stIconMaterial"],
.st-key-theme_btn button [data-testid="stMarkdownContainer"] *,
.st-key-theme_btn button [data-testid="stIconMaterial"],
.st-key-clear_cache_action [data-testid="stPopoverButton"] [data-testid="stMarkdownContainer"] *,
.st-key-clear_cache_action [data-testid="stPopoverButton"] [data-testid="stIconMaterial"],
.st-key-clear_cache_action [data-testid="stPopoverButton"] svg {
  color: var(--npc-ink) !important;
  white-space: nowrap !important;
}
.st-key-docs_btn button [data-testid="stMarkdownContainer"] p,
.st-key-theme_btn button [data-testid="stMarkdownContainer"] p,
.st-key-clear_cache_action [data-testid="stPopoverButton"] [data-testid="stMarkdownContainer"] p {
  font-size: 0.84rem !important;
  font-weight: 500 !important;
  margin: 0 !important;
  line-height: 1.2 !important;
  white-space: nowrap !important;
}

@media (max-width: 960px) {
  .st-key-npc_header_bar {
    padding-bottom: 12px;
  }
  .npc-header {
    gap: 12px;
  }
  .npc-mark {
    width: 40px;
    height: 40px;
    padding: 4px;
    border-radius: 8px;
  }
  [data-testid="stMarkdownContainer"] .npc-title,
  .npc-title {
    font-size: 1.15rem !important;
  }
  [data-testid="stMarkdownContainer"] .npc-subtitle,
  .npc-subtitle {
    font-size: 0.82rem !important;
  }
  .st-key-docs_btn button [data-testid="stMarkdownContainer"],
  .st-key-theme_btn button [data-testid="stMarkdownContainer"],
  .st-key-clear_cache_action [data-testid="stPopoverButton"] [data-testid="stMarkdownContainer"] {
    display: none !important;
  }
  .st-key-clear_cache_action [data-testid="stPopoverButton"] > div:not([data-testid="stMarkdownContainer"]),
  .st-key-clear_cache_action [data-testid="stPopoverButton"] > span[data-testid="stIconMaterial"]:not(:first-child),
  .st-key-clear_cache_action [data-testid="stPopoverButton"] > svg {
    display: none !important;
  }
  .st-key-docs_btn button > span,
  .st-key-theme_btn button > span,
  .st-key-clear_cache_action [data-testid="stPopoverButton"] > span,
  .st-key-docs_btn button [data-testid="stIconMaterial"],
  .st-key-theme_btn button [data-testid="stIconMaterial"],
  .st-key-clear_cache_action [data-testid="stPopoverButton"] [data-testid="stIconMaterial"] {
    margin: 0 !important;
    padding: 0 !important;
  }
  .st-key-docs_btn button,
  .st-key-theme_btn button,
  .st-key-clear_cache_action [data-testid="stPopoverButton"] {
    min-width: 40px !important;
    width: 40px !important;
    height: 40px !important;
    min-height: 40px !important;
    padding: 0 !important;
    gap: 0 !important;
  }
}

@media (max-width: 600px) {
  .block-container {
    padding-left: 16px;
    padding-right: 16px;
  }
  .npc-header {
    gap: 8px;
  }
  [data-testid="stMarkdownContainer"] .npc-title,
  .npc-title {
    font-size: 1.05rem !important;
  }
  [data-testid="stMarkdownContainer"] .npc-ruo-badge,
  .npc-ruo-badge {
    font-size: 0.68rem;
    padding: 2px 6px;
  }
  .st-key-npc_header_bar [data-testid="stHorizontalBlock"] {
    gap: 8px !important;
  }
  .st-key-npc_header_bar .st-key-npc_header_actions {
    gap: 6px !important;
  }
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
.npc-pacs-badges {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  margin: 4px 0 8px 0;
}
.npc-pacs-pill {
  display: inline-flex;
  align-items: center;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 500;
  border: 1px solid var(--npc-line);
  background: var(--npc-surface-2);
  color: var(--npc-muted);
}
.npc-pacs-pill.proto {
  font-family: 'IBM Plex Mono', monospace;
  color: var(--npc-ink);
}
.npc-pacs-pill.rw {
  color: var(--npc-accent-ink);
}
.npc-pacs-pill.ok {
  color: var(--npc-neg);
  background: var(--npc-neg-bg);
  border-color: transparent;
}
.npc-pacs-pill.err {
  color: var(--npc-pos);
  background: var(--npc-pos-bg);
  border-color: transparent;
}
.npc-pacs-preview {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.76rem;
  line-height: 1.5;
  background: var(--npc-surface-2);
  border: 1px solid var(--npc-line);
  border-radius: 6px;
  padding: 8px 10px;
  color: var(--npc-ink);
  white-space: pre-wrap;
  margin: 6px 0 10px 0;
}
.npc-pacs-lock {
  font-size: 0.8rem;
  color: var(--npc-muted);
  background: var(--npc-surface-2);
  border: 1px solid var(--npc-line);
  border-radius: 6px;
  padding: 8px 10px;
  margin: 6px 0 8px 0;
}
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
  --npc-cyan: #0369A1;
  --npc-svg-grid: #D5DCE8;
  --npc-svg-card: #FFFFFF;
  --npc-svg-card-alt: #F4F6FA;
  --npc-svg-accent-soft: #EFEBF9;
  --npc-svg-cyan-soft: #E0F2FE;
  --npc-svg-warn-soft: #FEF3C7;
  --npc-svg-pos-soft: #FEE2E2;
  --npc-svg-neg-soft: #D1FAE5;
  --npc-svg-mri-bg: #E6EBF3;
  --npc-svg-mri-mid: #C9D3E4;
  --npc-svg-mri-hi: #9BAAC4;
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
[data-testid="stFileUploaderDropzone"] button, button[kind="secondary"],
[data-testid="stBaseButton-secondary"], [data-testid="stPopoverButton"] {
  background: var(--npc-surface) !important;
  border-color: var(--npc-line) !important;
  color: var(--npc-ink) !important;
}
button[kind="primary"], [data-testid="stBaseButton-primary"] {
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
.npc-pacs-pill.ok { color: var(--npc-neg) !important; background: var(--npc-neg-bg) !important; }
.npc-pacs-pill.err { color: var(--npc-pos) !important; background: var(--npc-pos-bg) !important; }
.npc-pacs-pill.rw { color: var(--npc-accent-ink) !important; }
.npc-pacs-lock { color: var(--npc-muted) !important; }
</style>
"""


def _brand_mark_svg() -> str:
    """Adaptive inline SVG sagittal MRI reticle mark derived from img/banner.svg."""
    return (
        '<svg class="npc-mark" viewBox="0 0 240 220" preserveAspectRatio="xMidYMid meet" fill="none" xmlns="http://www.w3.org/2000/svg" '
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


def _draw_attention_grid_rgb(rgb: np.ndarray, res, scale: int) -> np.ndarray:
    """Draw the effective self-attention resolution grid onto an RGB uint8 axial slice."""
    h_px, w_px = rgb.shape[:2]
    base_w = max(1, w_px // max(1, scale))
    base_h = max(1, h_px // max(1, scale))
    if compute_attention_grid is not None:
        spec = compute_attention_grid(
            base_w,
            base_h,
            dual_crop=bool(getattr(res, "dual_crop", False)),
            lr_merge=bool(getattr(res, "lr_merge", False)),
        )
        x_edges = spec["xEdges"]
        y_edges = spec["yEdges"]
        interp_cells = spec.get("interpolatedCells", [])
    else:
        x_edges = [i * base_w / 8.0 for i in range(9)]
        y_edges = [j * base_h / 8.0 for j in range(9)]
        interp_cells = []

    out = rgb.copy()
    sx = float(w_px) / float(base_w)
    sy = float(h_px) / float(base_h)
    if interp_cells:
        overlay = out.copy()
        for ci, ri in interp_cells:
            if 0 <= ci < len(x_edges) - 1 and 0 <= ri < len(y_edges) - 1:
                x0, x1 = int(round(x_edges[ci] * sx)), int(round(x_edges[ci + 1] * sx))
                y0, y1 = int(round(y_edges[ri] * sy)), int(round(y_edges[ri + 1] * sy))
                cv2.line(overlay, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), (255, 255, 255), 1, cv2.LINE_AA)
                cv2.line(overlay, (x1 - 2, y0 + 2), (x0 + 2, y1 - 2), (255, 255, 255), 1, cv2.LINE_AA)
        out = cv2.addWeighted(overlay, 0.22, out, 0.78, 0.0)

    dark = out.copy()
    for x in x_edges:
        xi = min(w_px - 1, max(0, int(round(x * sx))))
        cv2.line(dark, (xi, 0), (xi, h_px - 1), (0, 0, 0), 2)
    for y in y_edges:
        yi = min(h_px - 1, max(0, int(round(y * sy))))
        cv2.line(dark, (0, yi), (w_px - 1, yi), (0, 0, 0), 2)
    out = cv2.addWeighted(dark, 0.45, out, 0.55, 0.0)

    light = out.copy()
    for x in x_edges:
        xi = min(w_px - 1, max(0, int(round(x * sx))))
        cv2.line(light, (xi, 0), (xi, h_px - 1), (255, 255, 255), 1)
    for y in y_edges:
        yi = min(h_px - 1, max(0, int(round(y * sy))))
        cv2.line(light, (0, yi), (w_px - 1, yi), (255, 255, 255), 1)
    return cv2.addWeighted(light, 0.48, out, 0.52, 0.0)


def _compose_slice(res, norm, k: int, win: tuple, thr: tuple, alpha: float, overlay: bool, outline: bool,
                   scale: int, label: str = "", show_grid: bool = False) -> np.ndarray:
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
    if show_grid:
        rgb = _draw_attention_grid_rgb(rgb, res, scale)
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
               overlay: bool, mode: str, layer: int, thr: tuple, alpha: float,
               show_grid: bool = False) -> bytes:
    del input_hash, mode, layer
    return _jpeg(_compose_slice(_res, _norm, k, win, thr, alpha, overlay, outline, scale, show_grid=show_grid))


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
    if res.input_kind == "dicom" and tags.get("PatientName"):
        chips.append(("Patient Name", str(tags["PatientName"])))
    if tags.get("BodyPartExamined"):
        chips.append(("Scan position", str(tags["BodyPartExamined"])))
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
        badges.append('<span class="npc-badge dual" title="Approach 1a: locked (0,0) score + 2-pass ±16 px replicate-padded Exact-RF attention">D1 ±16 px RF</span>')
    if getattr(res, "lr_merge", False):
        badges.append('<span class="npc-badge dual" title="Patient left-right mirror merge (symmetric TTA): averaged original & mirrored logits and flip-aligned attention maps">L↔R Merge</span>')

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


def _has_rank_score(s: Any) -> bool:
    """Return True when a series object carries a numeric DICOM tag-based ``t2w_fs_score``."""
    return hasattr(s, "t2w_fs_score") and getattr(s, "t2w_fs_score", None) is not None


def _apply_rank_badge(label: str, s: Any) -> str:
    """Prefix/suffix a series label with its rank score and tier badge."""
    score_int = int(round(float(getattr(s, "t2w_fs_score", 0.0))))
    tier = str(getattr(s, "rank_tier", "") or "").strip().lower()
    if tier == "recommended":
        return f"★ [{score_int}] {label} (Recommended)"
    if tier == "possible":
        return f"[{score_int}] {label} (Possible)"
    return f"[{score_int}] {label}"


def _format_rank_reasons(s: Any) -> str:
    """Format a series object's ``rank_reasons`` list into a concise UI caption."""
    reasons = getattr(s, "rank_reasons", None)
    if not reasons:
        return ""
    cleaned = [str(r).strip() for r in reasons if str(r).strip()]
    return f"Match reasons: {' · '.join(cleaned)}" if cleaned else ""


def _sort_series_by_rank(series_list: Sequence[Any]) -> List[Any]:
    """Stably sort series by descending ``t2w_fs_score`` when any item is ranked."""
    items = list(series_list or ())
    if not items or not any(_has_rank_score(s) for s in items):
        return items
    return sorted(items, key=lambda s: -float(getattr(s, "t2w_fs_score", 0.0) or 0.0))


def _series_label(s) -> str:
    label = f"{s.description or '(no description)'} · {s.n_files} files"
    if _has_rank_score(s):
        return _apply_rank_badge(label, s)
    return f"{label} (T2w-fs)" if getattr(s, "is_t2w_fs", False) else label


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
    for field in ("up_dir", "scan_dir", "pacs_dir"):
        d = scan.get(field)
        if isinstance(d, Path):
            if cleanup is not None and d in cleanup.dirs:
                cleanup.dirs.remove(d)
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)


def _prune_pacs_source() -> None:
    """Clear active PACS source metadata and delete any ephemeral pulled DICOM temp dir."""
    src = st.session_state.pop("pacs_source", None)
    if not isinstance(src, dict):
        return
    d = src.get("dicom_dir")
    if not d:
        return
    p = Path(d)
    cleanup = st.session_state.get("cleanup")
    if cleanup is not None and p in cleanup.dirs:
        cleanup.dirs.remove(p)
    if p.exists():
        shutil.rmtree(p, ignore_errors=True)


def _clear_case_state(clear_scan: bool = True) -> None:
    """Clear inference outcomes, errors, download readiness flags, and optionally the active scan."""
    for key in (
        "outcomes",
        "error",
        "run_id",
        "nifti_ready",
        "report_ready",
        "zip_ready",
        "dicom_zip_cache",
        "pacs_push_status",
        "last_run_series_uid",
        "_docs_preserved_outcomes",
    ):
        st.session_state.pop(key, None)
    if clear_scan:
        _prune_scan_dirs(st.session_state.pop("scan", None))
        _prune_pacs_source()


# ============================================================================================================
# PACS integration helpers (lazy / optional import so UI works standalone too)
# ============================================================================================================
def _pacs_available() -> bool:
    """Return True when the optional ``pacs`` package (config + adapters) is importable."""
    try:
        from pacs.adapters import create_pacs_client  # noqa: F401
        from pacs.config import load_pacs_profiles  # noqa: F401
        return True
    except ImportError:
        return False


def _pacs_series_label(s: Any) -> str:
    """Format a PACS ``SeriesSummary`` for series selection dropdowns."""
    num = str(getattr(s, "series_number", "") or "").strip()
    desc = (
        getattr(s, "series_description", "")
        or getattr(s, "protocol_name", "")
        or "(no description)"
    ).strip()
    mod = str(getattr(s, "modality", "") or "").strip()
    body_part = str(getattr(s, "body_part_examined", "") or "").strip()
    n_inst = getattr(s, "num_instances", None)
    parts: List[str] = []
    if num:
        parts.append(f"#{num}")
    parts.append(desc)
    if mod:
        parts.append(mod)
    if body_part:
        parts.append(body_part)
    if n_inst is not None:
        count = int(n_inst)
        parts.append(f"{count} {'instance' if count == 1 else 'instances'}")
    label = " · ".join(parts)
    if _has_rank_score(s):
        return _apply_rank_badge(label, s)
    return f"{label} (T2w-fs)" if getattr(s, "is_t2w_fs", False) else label


def _filter_series_with_breakdown(
    series_list: Sequence[Any],
    *,
    exclude_single_instance: bool = True,
    exclude_non_axial_and_contrast: bool = True,
) -> Tuple[List[Any], Dict[str, int]]:
    """Filter DICOM/PACS series and return ``(visible_series, breakdown)``.

    ``breakdown`` contains mutually exclusive counts for ``single_instance``,
    ``non_axial``, ``post_contrast``, and ``total_hidden``. Missing ``plane``
    defaults to ``"unknown"`` and missing ``is_post_contrast`` defaults to
    ``False`` so legacy unranked objects are never hidden by the plane/contrast
    filter.
    """
    all_series = list(series_list or ())
    visible: List[Any] = []
    n_single = 0
    n_non_axial = 0
    n_post_contrast = 0

    for s in all_series:
        is_single = False
        if exclude_single_instance:
            n_inst = getattr(s, "num_instances", None)
            if n_inst is not None:
                try:
                    is_single = int(n_inst) == 1
                except (TypeError, ValueError):
                    is_single = False

        plane = str(getattr(s, "plane", "unknown") or "unknown").strip().lower()
        is_non_axial = plane in ("coronal", "sagittal")
        is_post_contrast = bool(getattr(s, "is_post_contrast", False))

        if exclude_single_instance and is_single:
            n_single += 1
            continue
        if exclude_non_axial_and_contrast and is_non_axial:
            n_non_axial += 1
            continue
        if exclude_non_axial_and_contrast and is_post_contrast:
            n_post_contrast += 1
            continue
        visible.append(s)

    return visible, {
        "single_instance": n_single,
        "non_axial": n_non_axial,
        "post_contrast": n_post_contrast,
        "total_hidden": n_single + n_non_axial + n_post_contrast,
    }


def _filter_pacs_series(
    series_list: Sequence[Any],
    *,
    exclude_single_instance: bool = True,
    exclude_non_axial_and_contrast: bool = True,
) -> Tuple[List[Any], int]:
    """Filter PACS series, returning ``(visible_series, hidden_count)``.

    Keeps multi-instance (``>= 2``), zero, unknown (``None``), or non-numeric
    ``num_instances`` entries. When ``exclude_non_axial_and_contrast`` is True,
    hides series with ``plane in ("coronal", "sagittal")`` or truthy
    ``is_post_contrast``; items missing those attributes are kept.
    """
    visible, breakdown = _filter_series_with_breakdown(
        series_list,
        exclude_single_instance=exclude_single_instance,
        exclude_non_axial_and_contrast=exclude_non_axial_and_contrast,
    )
    return visible, breakdown["total_hidden"]


def _format_hidden_series_caption(breakdown: Dict[str, int]) -> str:
    """Format a concise hidden-series breakdown caption for the series selector."""
    parts: List[str] = []
    if breakdown.get("single_instance", 0) > 0:
        parts.append(f"{breakdown['single_instance']} single-instance")
    if breakdown.get("non_axial", 0) > 0:
        parts.append(f"{breakdown['non_axial']} coronal/sagittal")
    if breakdown.get("post_contrast", 0) > 0:
        parts.append(f"{breakdown['post_contrast']} post-contrast")
    return f"Hiding {', '.join(parts)} series." if parts else ""


def _pacs_series_tag_preview(
    series_prefix: str = "AI NPC Research",
    *,
    include_pdf: bool = True,
    include_sc: bool = True,
    include_seg: bool = True,
) -> List[str]:
    """Return the exact DICOM SeriesDescriptions that will be generated for selected artifacts."""
    prefix = (series_prefix or "AI NPC Research").strip()
    tags: List[str] = []
    if include_pdf:
        tags.append(f"{prefix} - Screening Report (PDF)")
    if include_sc:
        tags.append(f"{prefix} - Self-Attention Map (SC)")
    if include_seg:
        tags.append(f"{prefix} - Tumour Mask (SEG)")
    return tags


def _can_push_to_pacs(profile: Any, confirmed: bool) -> Tuple[bool, Optional[str]]:
    """Enforce profile ``allow_push`` and explicit user confirmation before DICOM write-back."""
    if profile is None:
        return False, "Select a target PACS profile."
    name = str(getattr(profile, "name", "unknown"))
    if not getattr(profile, "allow_push", False):
        return (
            False,
            f"Push disabled for profile '{name}' (set allow_push: true in your local PACS config to enable)",
        )
    if not confirmed:
        return False, f"Confirm pushing these AI-research DICOM series to {name} before continuing."
    return True, None


def _collect_source_dicom_files(
    res: Any,
    scan: Optional[dict] = None,
    pacs_source: Optional[dict] = None,
    selected_series_uid: Optional[str] = None,
) -> List[Path]:
    """Resolve existing source DICOM slice paths for an inference result, or ``[]`` for non-DICOM cases."""
    if getattr(res, "input_kind", None) != "dicom":
        return []
    if pacs_source and pacs_source.get("dicom_files"):
        pacs_paths = [Path(p) for p in pacs_source["dicom_files"] if Path(p).is_file()]
        if pacs_paths:
            return pacs_paths
    if not scan:
        return []
    series_list = scan.get("series") or []
    if series_list:
        chosen = None
        if selected_series_uid:
            chosen = next((s for s in series_list if getattr(s, "uid", None) == selected_series_uid), None)
        if chosen is None and len(series_list) == 1:
            chosen = series_list[0]
        if chosen is None:
            tags = getattr(res, "dicom_tags", None) or {}
            desc = str(tags.get("description", "") or "").strip()
            snum = str(tags.get("series_number", "") or "").strip()
            if desc or snum:
                chosen = next(
                    (
                        s
                        for s in series_list
                        if (not desc or getattr(s, "description", "") == desc)
                        and (not snum or str(getattr(s, "series_number", "")) == snum)
                    ),
                    None,
                )
            if chosen is None:
                chosen = next((s for s in series_list if getattr(s, "is_t2w_fs", False)), series_list[0])
        return [Path(p) for p in getattr(chosen, "files", []) if Path(p).is_file()]
    return [
        Path(p)
        for p in (scan.get("paths") or [])
        if Path(p).is_file() and not Path(p).name.lower().endswith((".nii", ".nii.gz", ".zip"))
    ]


def _flatten_exported_dicoms(exported: Any) -> List[Tuple[str, Path]]:
    """Normalize ``export_result_to_dicom_dir`` output into ``(category, Path)`` pairs."""
    items: List[Tuple[str, Path]] = []
    if isinstance(exported, dict):
        for category, paths in exported.items():
            for p in paths or ():
                path = Path(p)
                if path.is_file():
                    items.append((str(category), path))
    elif exported:
        for p in exported:
            path = Path(p)
            if path.is_file():
                items.append(("dicom", path))
    return items


def _build_dicom_zip_bytes(
    res: Any,
    source_dicoms: Sequence[Path],
    *,
    pdf_bytes: Optional[bytes] = None,
    include_pdf: bool = True,
    include_sc: bool = True,
    include_seg: bool = True,
    series_prefix: str = "AI NPC Research",
    colormap: str = "turbo",
    export_fn=None,
) -> bytes:
    """Export DICOM secondary outputs into an ephemeral directory and return a ZIP archive as bytes."""
    if export_fn is None:
        from pacs.dicom_export import export_result_to_dicom_dir as export_fn

    src_list = [Path(p) for p in source_dicoms]
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory(prefix="npc_dcmzip_") as tmp:
        exported = export_fn(
            res,
            src_list,
            Path(tmp),
            pdf_bytes=pdf_bytes,
            include_pdf=include_pdf,
            include_sc=include_sc,
            include_seg=include_seg,
            series_prefix=series_prefix,
            colormap=colormap,
        )
        entries = _flatten_exported_dicoms(exported)
        if not entries:
            raise RuntimeError("No DICOM artifacts were generated for the selected options.")
        used_names: set[str] = set()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for idx, (category, path) in enumerate(entries, start=1):
                safe_cat = _safe_filename(category, fallback="dicom")
                safe_name = _safe_filename(path.name, fallback=f"instance_{idx}.dcm")
                arcname = f"{safe_cat}/{safe_name}"
                if arcname in used_names:
                    arcname = f"{safe_cat}/{idx:03d}_{safe_name}"
                used_names.add(arcname)
                zf.write(path, arcname=arcname)
    return buf.getvalue()


def _stage_pacs_pull(pull_res: Any, profile_name: str) -> dict:
    """Register pulled ephemeral DICOM files into the active case scan and cleanup tracker."""
    _prune_pacs_source()
    _prune_scan_dirs(st.session_state.get("scan"))
    _clear_case_state(clear_scan=False)

    ephemeral = bool(getattr(pull_res, "ephemeral", True))
    raw_dir = getattr(pull_res, "dicom_dir", None)
    dicom_dir = Path(raw_dir) if (ephemeral and raw_dir) else None
    files = [str(Path(p)) for p in (getattr(pull_res, "files", None) or [])]

    st.session_state["pacs_source"] = {
        "profile": profile_name,
        "study_uid": str(getattr(pull_res, "study_instance_uid", "") or ""),
        "series_uid": str(getattr(pull_res, "series_instance_uid", "") or ""),
        "dicom_dir": dicom_dir,
        "dicom_files": files,
    }
    scan = {
        "key": (
            "pacs",
            profile_name,
            st.session_state["pacs_source"]["study_uid"],
            st.session_state["pacs_source"]["series_uid"],
        ),
        "paths": files,
        "pacs_dir": dicom_dir,
        **_analyse_paths(files),
    }
    st.session_state["scan"] = scan
    cleanup = st.session_state.get("cleanup")
    if cleanup is not None:
        if dicom_dir is not None:
            cleanup.dirs.append(dicom_dir)
        if isinstance(scan.get("scan_dir"), Path):
            cleanup.dirs.append(scan["scan_dir"])
    return scan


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
                     "input_kind", "normalized", "dual_crop", "lr_merge", "status", "error"])
    for i, oc in enumerate(outcomes, start=1):
        r = oc.result
        if r is not None:
            vol = _lesion_volume_cm3(getattr(r, "segmentation_image", None))
            writer.writerow([
                i, oc.name, r.case_id, f"{r.score * 100:.1f}", r.label,
                f"{vol:.2f}" if vol is not None else "",
                r.input_kind, "yes" if r.normalized else "no",
                "yes" if getattr(r, "dual_crop", False) else "no",
                "yes" if getattr(r, "lr_merge", False) else "no",
                "ok", "",
            ])
        else:
            writer.writerow([i, oc.name, "", "", "", "", "", "", "", "", "failed", oc.error or ""])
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


def _open_docs() -> None:
    st.session_state["page"] = "docs"
    st.query_params["page"] = "docs"
    if st.session_state.get("outcomes"):
        st.session_state["_docs_preserved_outcomes"] = True


def _close_docs() -> None:
    st.session_state["page"] = "app"
    st.query_params.pop("page", None)


def _toggle_docs() -> None:
    if st.session_state.get("page") == "docs":
        _close_docs()
    else:
        _open_docs()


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
            with st.expander("Attention Display Option", expanded=False):
                show_attn = st.checkbox("Show attention overlay", value=True)
                show_attn_grid = st.checkbox("Show attention resolution grid", value=False)
                if compute_attention_grid is not None:
                    h_disp, w_disp = axial_view(vol, 0).shape
                    grid_meta = compute_attention_grid(
                        w_disp,
                        h_disp,
                        dual_crop=bool(getattr(res, "dual_crop", False)),
                        lr_merge=bool(getattr(res, "lr_merge", False)),
                    )
                    st.caption(grid_meta["summary"])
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
                plain = _slice_img(
                    rid, res, None, k, win, bool(show_seg), 2, False, "", 0, (0, 0), 0.0,
                    show_grid=bool(show_attn_grid and not show_attn),
                )
                left.image(plain, caption=f"Slice {k}", use_container_width=True)
                if show_attn:
                    over = _slice_img(
                        rid, res, norm, k, win, bool(show_seg), 2, True,
                        show_grid=bool(show_attn_grid), **attn_key,
                    )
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
def _render_header(has_outcomes: bool, *, is_docs: bool = False) -> None:
    is_dark = st.session_state["theme"] == "dark"
    with st.container(key="npc_header_bar"):
        head_col, util_col = st.columns([8, 4], vertical_alignment="center")
        with head_col:
            st.markdown(
                f'<div class="npc-header">{_brand_mark_svg()}<div class="npc-brand-text">'
                '<div class="npc-title-row">'
                '<div class="npc-title" role="heading" aria-level="1">NPC Detection Pipeline</div>'
                '<span class="npc-ruo-badge">Research use only</span></div>'
                '<div class="npc-subtitle">AI screening for nasopharyngeal carcinoma on T2w-fs MRI</div>'
                '</div></div>',
                unsafe_allow_html=True,
            )
        with util_col:
            with st.container(key="npc_header_actions"):
                st.button(
                    "Screening" if is_docs else "Docs",
                    icon=":material/arrow_back:" if is_docs else ":material/menu_book:",
                    on_click=_toggle_docs,
                    key="docs_btn",
                    help=(
                        "Return to the NPC screening workspace (preserves loaded results)."
                        if is_docs
                        else "Read the illustrated guide explaining how the NPC pipeline works."
                    ),
                )
                st.button(
                    "Light" if is_dark else "Dark",
                    icon=":material/light_mode:" if is_dark else ":material/dark_mode:",
                    on_click=_flip_theme,
                    key="theme_btn",
                    help="Switch between dark PACS and light display themes.",
                )
                with st.container(key="clear_cache_action"):
                    with st.popover(
                        "Clear caches",
                        icon=":material/delete_sweep:",
                        help="Clear model, preprocessing, and render caches and reset shown results.",
                    ):
                        st.caption("Clear model, preprocessing, and render caches and reset shown results.")
                        if st.button(
                            "Confirm clear",
                            type="primary",
                            key="confirm_clear_cache_btn",
                            use_container_width=True,
                        ):
                            st.cache_data.clear()
                            st.cache_resource.clear()
                            clear_all_caches()
                            if clear_pacs_store is not None:
                                clear_pacs_store()
                            n_removed = cleanup_temp_dirs()
                            _clear_case_state(clear_scan=True)
                            for pacs_key in (
                                "pacs_echo",
                                "pacs_studies",
                                "pacs_series_cache",
                                "pacs_selected_study_uid",
                                "pacs_prev_study_row",
                                "pacs_active_profile",
                            ):
                                st.session_state.pop(pacs_key, None)
                            st.session_state["cleanup"].dirs.clear()
                            st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
                            st.session_state["pending_toast"] = f"All caches cleared ({n_removed} temp dir(s) removed)."
                            st.rerun()

    if not has_outcomes and not is_docs:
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


def _render_pacs_export_popover(res, rid: str, source_dicoms: List[Path]) -> None:
    """Explicit opt-in DICOM export (local ZIP dry-run) and PACS C-STORE/STOW-RS write-back popover."""
    from pacs.adapters import create_pacs_client
    from pacs.config import load_pacs_profiles
    from pacs.dicom_export import export_result_to_dicom_dir

    with st.popover("DICOM / PACS", icon=":material/cloud_upload:", use_container_width=True):
        try:
            profiles = load_pacs_profiles(include_mock=True)
        except Exception as exc:
            st.error(f"Could not load PACS profiles: {exc}")
            return

        profile_names = list(profiles.keys())
        pacs_src = st.session_state.get("pacs_source") or {}
        pull_profile = pacs_src.get("profile")
        prof_widget_key = f"pacs_push_profile_{rid}"
        default_prof = st.session_state.get(prof_widget_key) or (
            pull_profile if pull_profile in profiles else (profile_names[0] if profile_names else None)
        )
        preview_profile = profiles.get(default_prof) if default_prof else None
        series_prefix = (
            getattr(preview_profile, "push_series_prefix", None) or "AI NPC Research"
        )

        st.markdown("**Artifacts to include**")
        include_pdf = st.checkbox("Encapsulated PDF report", value=True, key=f"pacs_exp_pdf_{rid}")
        include_sc = st.checkbox(
            "Self-Attention Secondary Capture (SC)",
            value=True,
            key=f"pacs_exp_sc_{rid}",
        )
        has_seg = getattr(res, "segmentation_image", None) is not None
        include_seg = st.checkbox(
            "DICOM-SEG tumour mask",
            value=has_seg,
            disabled=not has_seg,
            key=f"pacs_exp_seg_{rid}",
            help=None if has_seg else "No localisation segmentation mask was produced for this run.",
        )
        effective_seg = bool(include_seg and has_seg)
        any_selected = bool(include_pdf or include_sc or effective_seg)

        preview_tags = _pacs_series_tag_preview(
            series_prefix,
            include_pdf=include_pdf,
            include_sc=include_sc,
            include_seg=effective_seg,
        )
        if preview_tags:
            preview_lines = "\n".join(f"• {tag}" for tag in preview_tags)
            st.markdown(
                f'<div class="npc-pacs-preview">SeriesDescriptions to write:\n{html.escape(preview_lines)}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("Select at least one artifact above to export or push.")

        zip_cache = st.session_state.setdefault("dicom_zip_cache", {})
        zip_key = (rid, include_pdf, include_sc, effective_seg, series_prefix)
        if zip_key in zip_cache:
            st.download_button(
                "Download DICOM ZIP",
                data=zip_cache[zip_key],
                file_name=f"{_safe_filename(res.case_id)}_dicom.zip",
                mime="application/zip",
                use_container_width=True,
                key=f"dl_dcm_zip_{rid}",
            )
        elif st.button(
            "Prepare DICOM bundle (ZIP)",
            key=f"prep_dcm_zip_{rid}",
            use_container_width=True,
            disabled=not any_selected,
        ):
            try:
                with st.spinner("Building local DICOM bundle..."):
                    pdf_bytes = _report_pdf(rid, res.case_id, res) if include_pdf else None
                    dcm_zip = _build_dicom_zip_bytes(
                        res,
                        source_dicoms,
                        pdf_bytes=pdf_bytes,
                        include_pdf=include_pdf,
                        include_sc=include_sc,
                        include_seg=effective_seg,
                        series_prefix=series_prefix,
                    )
                if len(zip_cache) >= 4:
                    zip_cache.pop(next(iter(zip_cache)))
                zip_cache[zip_key] = dcm_zip
                st.download_button(
                    "Download DICOM ZIP",
                    data=dcm_zip,
                    file_name=f"{_safe_filename(res.case_id)}_dicom.zip",
                    mime="application/zip",
                    use_container_width=True,
                    key=f"dl_dcm_zip_{rid}",
                )
            except Exception as exc:
                st.error(f"Failed to prepare DICOM bundle: {exc}")

        st.divider()
        st.markdown("**Push to PACS (opt-in)**")
        if not profile_names:
            st.info("No PACS profiles configured.")
            return

        default_idx = profile_names.index(default_prof) if default_prof in profile_names else 0
        target_name = st.selectbox(
            "Target PACS profile",
            options=profile_names,
            index=default_idx,
            key=prof_widget_key,
        )
        target_profile = profiles[target_name]
        allow_push = bool(getattr(target_profile, "allow_push", False))

        confirmed = False
        if not allow_push:
            _, lock_msg = _can_push_to_pacs(target_profile, False)
            st.markdown(
                f'<div class="npc-pacs-lock">&#128274; {html.escape(lock_msg or "")}</div>',
                unsafe_allow_html=True,
            )
            st.button(
                "Push to PACS",
                type="primary",
                disabled=True,
                key=f"push_pacs_btn_{rid}",
                use_container_width=True,
            )
        else:
            confirmed = st.checkbox(
                f"I confirm pushing these AI-research DICOM series to {target_name}",
                value=False,
                key=f"confirm_pacs_push_{rid}_{target_name}",
            )
            can_push, _ = _can_push_to_pacs(target_profile, confirmed)
            if st.button(
                "Push to PACS",
                type="primary",
                disabled=not (can_push and any_selected),
                key=f"push_pacs_btn_{rid}",
                use_container_width=True,
            ):
                tmp_dir = Path(tempfile.mkdtemp(prefix="npc_push_"))
                try:
                    with st.spinner(f"Exporting and pushing DICOM series to {target_name}..."):
                        push_prefix = (
                            getattr(target_profile, "push_series_prefix", None) or "AI NPC Research"
                        )
                        pdf_bytes = _report_pdf(rid, res.case_id, res) if include_pdf else None
                        exported = export_result_to_dicom_dir(
                            res,
                            source_dicoms,
                            tmp_dir,
                            pdf_bytes=pdf_bytes,
                            include_pdf=include_pdf,
                            include_sc=include_sc,
                            include_seg=effective_seg,
                            series_prefix=push_prefix,
                            colormap="turbo",
                        )
                        dcm_paths = [p for _, p in _flatten_exported_dicoms(exported)]
                        if not dcm_paths:
                            raise RuntimeError("No DICOM files were generated to push.")
                        client = create_pacs_client(target_profile)
                        push_res = client.push_instances(dcm_paths)
                    st.session_state["pacs_push_status"] = (rid, target_name, push_res)
                except Exception as exc:
                    st.session_state["pacs_push_status"] = (rid, target_name, str(exc))
                finally:
                    shutil.rmtree(tmp_dir, ignore_errors=True)

        push_state = st.session_state.get("pacs_push_status")
        if push_state and push_state[0] == rid:
            _, pushed_prof, payload = push_state
            if isinstance(payload, str):
                st.error(f"Push to '{pushed_prof}' failed: {payload}")
            elif getattr(payload, "ok", False):
                n_pushed = getattr(payload, "pushed_count", 0)
                uids = list(getattr(payload, "sop_instance_uids", None) or [])
                msg = getattr(payload, "message", "") or f"Pushed {n_pushed} DICOM instance(s)."
                st.success(f"{msg} ({n_pushed} instance(s) -> {pushed_prof})")
                if uids:
                    preview_uids = ", ".join(uids[:3]) + (f" (+{len(uids) - 3} more)" if len(uids) > 3 else "")
                    st.caption(f"SOPInstanceUIDs: `{preview_uids}`")
            else:
                st.error(getattr(payload, "message", "") or f"Push to '{pushed_prof}' failed.")


def _render_downloads(outcomes: List[CaseOutcome], res, rid: str, run_id: str) -> None:
    show_case_dl = res.segmentation_image is not None
    show_zip = len(outcomes) > 1 and any(o.result is not None and o.result.segmentation_image is not None for o in outcomes)
    source_dicoms = _collect_source_dicom_files(
        res,
        scan=st.session_state.get("scan"),
        pacs_source=st.session_state.get("pacs_source"),
        selected_series_uid=st.session_state.get("last_run_series_uid"),
    )
    show_pacs = _pacs_available() and bool(source_dicoms)

    specs: List[str] = []
    if show_case_dl:
        specs.append("nifti")
    specs.append("report")
    if show_zip:
        specs.append("zip")
    if show_pacs:
        specs.append("pacs")

    trailing = 7 - 2 * len(specs)
    col_widths = [2] * len(specs) + ([trailing] if trailing > 0 else [])
    cols = st.columns(col_widths, gap="small")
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
            elif kind == "pacs":
                _render_pacs_export_popover(res, rid, source_dicoms)


def _render_pacs_source() -> dict:
    """Render PACS profile, study query, series selection, and ephemeral pull controls."""
    from pacs.adapters import create_pacs_client
    from pacs.config import load_pacs_profiles

    empty_scan = {"key": None, "kind": None, "paths": [], "series": [], "error": None, "summary": None}
    try:
        profiles = load_pacs_profiles(include_mock=True)
    except Exception as exc:
        st.error(f"Failed to load PACS profiles: {exc}")
        return empty_scan

    profile_names = list(profiles.keys())
    if not profile_names:
        st.info("No PACS profiles configured. Add a profile in ~/.config/npc-pipeline/pacs.yaml.")
        return empty_scan

    saved_profile = st.session_state.get("pacs_active_profile")
    default_idx = profile_names.index(saved_profile) if saved_profile in profile_names else 0

    prof_col, test_col = st.columns([4, 1.5], vertical_alignment="bottom")
    with prof_col:
        profile_name = st.selectbox(
            "PACS profile",
            options=profile_names,
            index=default_idx,
            key="pacs_profile_select",
        )
    st.session_state["pacs_active_profile"] = profile_name
    profile = profiles[profile_name]

    with test_col:
        test_clicked = st.button(
            "Test connection",
            key="pacs_test_conn_btn",
            use_container_width=True,
        )

    echo_map = st.session_state.setdefault("pacs_echo", {})
    if test_clicked:
        try:
            with st.spinner("Testing PACS connection..."):
                echo_res = create_pacs_client(profile).echo()
        except Exception as exc:
            echo_res = type(
                "_EchoErr",
                (),
                {"ok": False, "latency_ms": 0.0, "message": str(exc), "protocol": getattr(profile, "protocol", ""), "server_info": ""},
            )()
        echo_map[profile_name] = echo_res

    proto = str(getattr(profile, "protocol", "") or "").upper() or "PACS"
    allow_push = bool(getattr(profile, "allow_push", False))
    pills = [
        f'<span class="npc-pacs-pill proto">{html.escape(proto)}</span>',
        f'<span class="npc-pacs-pill {"rw" if allow_push else ""}">{"push enabled" if allow_push else "read-only"}</span>',
    ]
    echo_res = echo_map.get(profile_name)
    if echo_res is not None:
        if getattr(echo_res, "ok", False):
            lat = int(round(float(getattr(echo_res, "latency_ms", 0.0) or 0.0)))
            raw_info = getattr(echo_res, "server_info", None)
            if isinstance(raw_info, dict):
                info = str(
                    raw_info.get("ae_title")
                    or raw_info.get("name")
                    or raw_info.get("version")
                    or raw_info.get("transport")
                    or getattr(echo_res, "protocol", "")
                    or proto
                )
            else:
                info = str(raw_info or getattr(echo_res, "protocol", "") or proto)
            pills.append(
                f'<span class="npc-pacs-pill ok">Connected · {lat} ms · {html.escape(info)}</span>'
            )
        else:
            msg = str(getattr(echo_res, "message", "") or "Connection failed")
            pills.append(f'<span class="npc-pacs-pill err">{html.escape(msg)}</span>')
    st.markdown(f'<div class="npc-pacs-badges">{"".join(pills)}</div>', unsafe_allow_html=True)

    r1_pid, r1_pname, r1_pos = st.columns([2, 2.2, 2.2])
    with r1_pid:
        patient_id = st.text_input("Patient ID", key="pacs_q_pid", placeholder="e.g. NPC_001 or *001*")
    with r1_pname:
        patient_name = st.text_input("Patient Name", key="pacs_q_pname", placeholder="e.g. CHAN* or *WONG*")
    with r1_pos:
        scan_position = st.text_input(
            "Scan position",
            key="pacs_q_pos",
            placeholder="e.g. NECK, HEAD, NASOPHARYNX",
            help="Filters DICOM BodyPartExamined (0018,0015), e.g. NECK, HEAD, PAROTID, NASOPHARYNX.",
        )

    c_acc, c_date, c_mod, c_btn = st.columns([2, 2, 1.2, 1.6], vertical_alignment="bottom")
    with c_acc:
        accession = st.text_input("Accession #", key="pacs_q_acc")
    with c_date:
        study_date = st.text_input("Study Date (YYYYMMDD)", key="pacs_q_date")
    with c_mod:
        modality = st.text_input("Modality", value="MR", key="pacs_q_mod")
    with c_btn:
        search_clicked = st.button("Search PACS", key="pacs_search_btn", use_container_width=True)

    if search_clicked:
        try:
            with st.spinner("Searching PACS studies..."):
                studies = create_pacs_client(profile).find_studies(
                    patient_id=patient_id.strip(),
                    patient_name=patient_name.strip(),
                    accession_number=accession.strip(),
                    study_date=study_date.strip(),
                    modality=modality.strip(),
                    body_part_examined=scan_position.strip(),
                    limit=50,
                )
            st.session_state["pacs_studies"] = {"profile": profile_name, "items": studies}
            st.session_state["pacs_prev_study_row"] = None
            first_uid = studies[0].study_instance_uid if studies else None
            st.session_state["pacs_selected_study_uid"] = first_uid
            st.session_state[f"pacs_study_sel_{profile_name}"] = first_uid
        except Exception as exc:
            st.error(f"PACS study query failed: {exc}")

    studies_state = st.session_state.get("pacs_studies")
    if studies_state and studies_state.get("profile") == profile_name:
        studies = studies_state.get("items") or []
        if not studies:
            st.info("No matching studies found in PACS.")
        else:
            study_rows = [
                {
                    "Patient ID": s.patient_id,
                    "Patient Name": s.patient_name,
                    "Study Date": _fmt_study_date(s.study_date),
                    "Scan Position": getattr(s, "body_part_examined", ""),
                    "Accession #": s.accession_number,
                    "Description": s.study_description,
                    "Modalities": ", ".join(s.modalities) if isinstance(s.modalities, (list, tuple, set)) else str(s.modalities),
                    "# Series": s.num_series,
                }
                for s in studies
            ]
            event = st.dataframe(
                study_rows,
                hide_index=True,
                use_container_width=True,
                on_select="rerun",
                selection_mode="single-row",
                key=f"pacs_studies_df_{profile_name}",
            )
            df_rows = event.selection.rows if event and hasattr(event, "selection") else []
            sel_key = f"pacs_study_sel_{profile_name}"
            if df_rows and df_rows[0] != st.session_state.get("pacs_prev_study_row"):
                st.session_state["pacs_prev_study_row"] = df_rows[0]
                chosen_uid = studies[df_rows[0]].study_instance_uid
                st.session_state["pacs_selected_study_uid"] = chosen_uid
                st.session_state[sel_key] = chosen_uid
                st.rerun()
            elif not df_rows:
                st.session_state["pacs_prev_study_row"] = None

            study_map = {s.study_instance_uid: s for s in studies}
            study_uids = list(study_map.keys())
            cur_uid = st.session_state.get("pacs_selected_study_uid")
            if cur_uid not in study_map:
                cur_uid = study_uids[0]
                st.session_state["pacs_selected_study_uid"] = cur_uid
                st.session_state[sel_key] = cur_uid

            selected_study_uid = st.selectbox(
                "Selected study",
                options=study_uids,
                format_func=lambda uid: " · ".join(
                    part
                    for part in (
                        study_map[uid].patient_id or "(no ID)",
                        study_map[uid].patient_name,
                        _fmt_study_date(study_map[uid].study_date) or "(no date)",
                        getattr(study_map[uid], "body_part_examined", ""),
                        study_map[uid].study_description,
                    )
                    if part
                ),
                key=sel_key,
            )
            st.session_state["pacs_selected_study_uid"] = selected_study_uid

            series_cache = st.session_state.setdefault("pacs_series_cache", {})
            series_cache_key = f"{profile_name}:{selected_study_uid}"
            if series_cache_key not in series_cache:
                try:
                    with st.spinner("Listing DICOM series..."):
                        series_cache[series_cache_key] = create_pacs_client(profile).find_series(selected_study_uid)
                except Exception as exc:
                    st.error(f"Failed to list series for study: {exc}")
                    series_cache[series_cache_key] = []

            pacs_series = series_cache.get(series_cache_key) or []
            if pacs_series:
                f_col1, f_col2 = st.columns(2)
                with f_col1:
                    exclude_single = st.checkbox(
                        "Exclude single-instance series (1 instance)",
                        value=True,
                        key="pacs_exclude_single_instance",
                        help=(
                            "Hides 1-instance series such as localizers, scouts, screenshots, or reports. "
                            "Untick to show single-instance or multi-frame DICOM series."
                        ),
                    )
                with f_col2:
                    exclude_plane_ce = st.checkbox(
                        "Hide Coronal/Sagittal & Post-Contrast",
                        value=True,
                        key="pacs_exclude_non_axial_contrast",
                        help=(
                            "Hides coronal/sagittal planes and post-contrast (+C/Gd) sequences by default. "
                            "Untick to view all sequences."
                        ),
                    )
                visible_series, breakdown = _filter_series_with_breakdown(
                    pacs_series,
                    exclude_single_instance=exclude_single,
                    exclude_non_axial_and_contrast=exclude_plane_ce,
                )
                visible_series = _sort_series_by_rank(visible_series)
                if breakdown["total_hidden"] > 0:
                    st.caption(_format_hidden_series_caption(breakdown))
                if not visible_series:
                    active_filters: List[str] = []
                    if exclude_single and breakdown["single_instance"] > 0:
                        active_filters.append("'Exclude single-instance series (1 instance)'")
                    if exclude_plane_ce and (breakdown["non_axial"] > 0 or breakdown["post_contrast"] > 0):
                        active_filters.append("'Hide Coronal/Sagittal & Post-Contrast'")
                    if active_filters:
                        untick_hint = f"Untick {' or '.join(active_filters)} to view them."
                    else:
                        untick_hint = "Untick the filter checkbox(es) above to view them."
                    st.info(
                        f"All {len(pacs_series)} series in this study were hidden by active filters. "
                        f"{untick_hint}"
                    )
                else:
                    if not any(
                        getattr(s, "is_t2w_fs", False)
                        or str(getattr(s, "rank_tier", "") or "").strip().lower() == "recommended"
                        for s in visible_series
                    ):
                        st.warning(
                            "No series in this study was identified as T2w-fs by description/protocol; "
                            "the first series is preselected. Please verify below."
                        )
                    ser_labels = {s.series_instance_uid: _pacs_series_label(s) for s in visible_series}
                    ser_by_uid = {s.series_instance_uid: s for s in visible_series}
                    ser_uids = list(ser_labels.keys())
                    default_ser_idx = (
                        0
                        if any(_has_rank_score(s) for s in visible_series)
                        else next(
                            (i for i, s in enumerate(visible_series) if getattr(s, "is_t2w_fs", False)),
                            0,
                        )
                    )
                    sel_series_key = f"pacs_series_sel_{series_cache_key}"
                    if sel_series_key in st.session_state and st.session_state[sel_series_key] not in ser_uids:
                        del st.session_state[sel_series_key]
                    ser_col, pull_col = st.columns([4, 1.6], vertical_alignment="bottom")
                    with ser_col:
                        selected_series_uid = st.selectbox(
                            "Series to pull",
                            options=ser_uids,
                            index=default_ser_idx,
                            format_func=ser_labels.get,
                            key=sel_series_key,
                        )
                    with pull_col:
                        pull_clicked = st.button(
                            "Pull selected series",
                            key="pacs_pull_btn",
                            use_container_width=True,
                        )
                    reasons_caption = _format_rank_reasons(ser_by_uid.get(selected_series_uid))
                    if reasons_caption:
                        st.caption(reasons_caption)
                    if pull_clicked:
                        try:
                            with st.spinner("Pulling DICOM series from PACS..."):
                                pull_res = create_pacs_client(profile).pull_series(
                                    selected_study_uid,
                                    selected_series_uid,
                                )
                            if not getattr(pull_res, "files", None):
                                st.error("The selected series returned no DICOM files.")
                            else:
                                _stage_pacs_pull(pull_res, profile_name)
                                extracted_contrast = getattr(pull_res, "extracted_contrast", "")
                                if extracted_contrast:
                                    orig_count = getattr(pull_res, "original_file_count", len(pull_res.files))
                                    st.toast(
                                        f"Pulled & extracted {len(pull_res.files)} DIXON {extracted_contrast} "
                                        f"file(s) (from {orig_count} instance(s))."
                                    )
                                else:
                                    st.toast(
                                        f"Pulled {len(pull_res.files)} DICOM file(s) into ephemeral session storage."
                                    )
                        except Exception as exc:
                            st.error(f"Failed to pull series from PACS: {exc}")
            else:
                st.info("No series found for the selected study.")

    pacs_src = st.session_state.get("pacs_source")
    cached_scan = st.session_state.get("scan")
    if pacs_src and cached_scan and isinstance(cached_scan.get("key"), tuple) and cached_scan["key"][0] == "pacs":
        clr_l, clr_r = st.columns([4, 1.6], vertical_alignment="center")
        with clr_l:
            st.caption(
                f"Staged from PACS profile `{pacs_src.get('profile', '')}` "
                f"({len(pacs_src.get('dicom_files') or [])} file(s) in ephemeral session storage)."
            )
        with clr_r:
            if st.button("Clear pulled series", key="pacs_clear_pull_btn", use_container_width=True):
                _clear_case_state(clear_scan=True)
                st.rerun()
        return cached_scan
    return empty_scan


def main() -> None:
    st.set_page_config(page_title="NPC Detection Pipeline", layout="wide", initial_sidebar_state="collapsed")

    if "cleanup" not in st.session_state:
        st.session_state["cleanup"] = SessionCleanup([])

    if "theme" not in st.session_state:
        st.session_state["theme"] = "light" if st.query_params.get("theme") == "light" else "dark"

    if "page" not in st.session_state:
        st.session_state["page"] = "docs" if st.query_params.get("page") == "docs" else "app"

    st.markdown(BASE_CSS + (LIGHT_CSS if st.session_state["theme"] == "light" else ""), unsafe_allow_html=True)

    if pending_toast := st.session_state.pop("pending_toast", None):
        st.toast(pending_toast)

    outcomes = st.session_state.get("outcomes")
    is_docs = st.session_state.get("page") == "docs"
    _render_header(has_outcomes=bool(outcomes), is_docs=is_docs)

    if is_docs:
        render_docs_page(
            on_back=_close_docs,
            has_outcomes=bool(outcomes),
            theme=st.session_state["theme"],
        )
        _footer()
        return

    st.markdown('<div class="npc-section">Case</div>', unsafe_allow_html=True)
    upload_root = os.environ.get("NPC_UPLOAD_ROOT")
    pacs_enabled = _pacs_available()

    if not st.session_state.get("running"):
        with st.container(border=True):
            source_options = (
                ["Files", "Folder"]
                + (["Server path"] if upload_root else [])
                + (["PACS"] if pacs_enabled else [])
            )
            active_mode = st.session_state.get("active_input_mode")
            if active_mode not in source_options:
                active_mode = source_options[0]
                st.session_state["active_input_mode"] = active_mode
            up_mode = st.radio(
                "Input source",
                source_options,
                index=source_options.index(active_mode),
                horizontal=True,
                label_visibility="collapsed",
            )
            if up_mode != active_mode:
                _clear_case_state(clear_scan=True)
                st.session_state["active_input_mode"] = up_mode
            scan = {"key": None, "kind": None, "paths": [], "series": [], "error": None, "summary": None}

            if up_mode == "PACS":
                scan = _render_pacs_source()
            elif up_mode == "Server path":
                st.caption(f"Allowed root: `{Path(upload_root).resolve()}`")
                server_path = st.text_input(
                    "Server-side folder path",
                    placeholder=str(Path(upload_root).resolve() / "patient_001"),
                    help="Path to a folder or file inside NPC_UPLOAD_ROOT.",
                )
                if server_path.strip():
                    st.session_state.pop("_docs_preserved_outcomes", None)
                    server_files, server_err = _resolve_server_path(server_path.strip())
                    if server_err:
                        scan["error"] = server_err
                        _clear_case_state(clear_scan=True)
                    else:
                        scan = _scan_server_files(server_files)
                else:
                    if not st.session_state.get("_docs_preserved_outcomes") and (
                        st.session_state.get("scan") or st.session_state.get("outcomes") or st.session_state.get("error")
                    ):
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
                    st.session_state.pop("_docs_preserved_outcomes", None)
                    scan = _scan_uploads(uploads)
                else:
                    if not st.session_state.get("_docs_preserved_outcomes") and (
                        st.session_state.get("scan") or st.session_state.get("outcomes") or st.session_state.get("error")
                    ):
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
            upload_all_hidden = False
            series_uid = None
            if len(series) > 1:
                has_filterable_upload = any(
                    str(getattr(s, "plane", "unknown") or "unknown").strip().lower() in ("coronal", "sagittal")
                    or bool(getattr(s, "is_post_contrast", False))
                    for s in series
                )
                if has_filterable_upload:
                    exclude_upload_plane_ce = st.checkbox(
                        "Hide Coronal/Sagittal & Post-Contrast",
                        value=True,
                        key=f"upload_exclude_non_axial_{abs(hash(scan['key']))}",
                        help=(
                            "Hides coronal/sagittal planes and post-contrast (+C/Gd) sequences by default. "
                            "Untick to view all sequences."
                        ),
                    )
                else:
                    exclude_upload_plane_ce = False

                visible_upload_series, upload_breakdown = _filter_series_with_breakdown(
                    series,
                    exclude_single_instance=False,
                    exclude_non_axial_and_contrast=exclude_upload_plane_ce,
                )
                visible_upload_series = _sort_series_by_rank(visible_upload_series)
                if upload_breakdown["total_hidden"] > 0:
                    st.caption(_format_hidden_series_caption(upload_breakdown))

                if not visible_upload_series:
                    upload_all_hidden = True
                    st.info(
                        f"All {len(series)} DICOM series were hidden by 'Hide Coronal/Sagittal & Post-Contrast'. "
                        "Untick it to view all series."
                    )
                else:
                    if not any(
                        getattr(s, "is_t2w_fs", False)
                        or str(getattr(s, "rank_tier", "") or "").strip().lower() == "recommended"
                        for s in visible_upload_series
                    ):
                        st.warning("No series was identified as T2w-fs by description/protocol; the first series is "
                                   "preselected. Please verify the selected series below.")
                    all_series = st.checkbox(
                        "Score all T2w-fs series",
                        value=False,
                        help="Each T2w-fs series is scored as a separate case. Other sequences are skipped "
                             "unless you also tick the option below.",
                    )
                    if all_series and not all(getattr(s, "is_t2w_fs", False) for s in visible_upload_series):
                        include_non_t2w = st.checkbox(
                            "Also score series not identified as T2w-fs",
                            value=False,
                            help="The model is trained on T2w-fs images; scores for other sequences "
                                 "are not meaningful and are flagged with a warning.",
                        )
                    if not all_series:
                        labels = {s.uid: _series_label(s) for s in visible_upload_series}
                        upload_by_uid = {s.uid: s for s in visible_upload_series}
                        upload_uids = list(labels.keys())
                        default = (
                            0
                            if any(_has_rank_score(s) for s in visible_upload_series)
                            else next(
                                (i for i, s in enumerate(visible_upload_series) if getattr(s, "is_t2w_fs", False)),
                                0,
                            )
                        )
                        sel_key = f"series_uid_{abs(hash(scan['key']))}"
                        if sel_key in st.session_state and st.session_state[sel_key] not in upload_uids:
                            del st.session_state[sel_key]
                        series_uid = st.selectbox(
                            "DICOM series (choose the T2w-fs series)",
                            options=upload_uids,
                            index=default,
                            format_func=labels.get,
                            key=sel_key,
                        )
                        reasons_caption = _format_rank_reasons(upload_by_uid.get(series_uid))
                        if reasons_caption:
                            st.caption(reasons_caption)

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
                        "Enhanced attention — D1 (±16 px Exact-RF)",
                        value=False,
                        help=(
                            "Replaces legacy dual-crop: locks malignancy score to the validated unshifted (0,0) "
                            "pass (zero score drift) while fusing two independent ±16 px replicate-padded "
                            "Exact-RF passes to close the 64 px midline gap (~3x discriminator time, zero extra VRAM)."
                        ),
                    )
                    lr_merge = st.checkbox(
                        "L↔R mirror merge (symmetric TTA)",
                        value=False,
                        help=(
                            "Runs both original and patient left-right mirrored orientations, averages logits, "
                            "and merges flip-aligned attention maps to reduce laterality bias and airway false "
                            "positives. Works with both Original and D1 (~2x discriminator time, zero extra VRAM)."
                        ),
                    )
            with opt_r:
                run = st.button(
                    "Run inference",
                    type="primary",
                    use_container_width=True,
                    key="run_btn",
                    disabled=not scan["paths"] or bool(scan["error"]) or upload_all_hidden,
                )

        if run and scan["paths"]:
            _clear_case_state(clear_scan=False)
            st.session_state["last_run_series_uid"] = series_uid
            st.session_state["run_params"] = {
                "paths": scan["paths"],
                "normalize": normalize,
                "localize": localize,
                "dual_crop": dual_crop,
                "lr_merge": lr_merge,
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
                lr_merge=params.get("lr_merge", False),
                all_series=params["all_series"],
                include_non_t2w_fs=params["include_non_t2w"],
                with_attention=True,
                series_uid=params["series_uid"],
                progress=lambda frac, msg: bar.progress(min(frac, 1.0), text=msg),
            )
            st.session_state["outcomes"] = new_outcomes
            st.session_state["run_id"] = uuid.uuid4().hex
            # Running inference unmounts st.file_uploader/st.text_input for one rerun,
            # causing Streamlit >=1.50 to clear their widget values on return; preserve
            # outcomes until the user uploads/enters a new case or clears caches.
            st.session_state["_docs_preserved_outcomes"] = True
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
    rid = (
        f"{res.input_hash}:dual={int(res.dual_crop)}"
        f":lr={int(getattr(res, 'lr_merge', False))}:norm={res.normalized}:seg={res.segmentation is not None}"
    )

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
