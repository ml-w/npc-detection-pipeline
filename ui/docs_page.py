"""Illustrated documentation page ("How it works") for the NPC Detection Pipeline.

All vector figures are emitted as offline inline SVG (zero external URLs) and
style themselves via the application's CSS custom properties so they stay crisp
and WCAG-legible across both Dark PACS and Light Daylight Clinic themes.
"""
from __future__ import annotations

import base64
import html
import re
from functools import lru_cache
from pathlib import Path
from typing import Callable

import streamlit as st

_ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "docs"

DOCS_CSS = """
<style>
.npc-docs-top-status {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 12px;
  border-radius: 8px;
  border: 1px solid var(--npc-line);
  background: var(--npc-surface);
  font-size: 0.82rem;
  font-weight: 500;
  line-height: 1.25;
}
[data-testid="stMarkdownContainer"] .npc-docs-top-status,
.npc-docs-top-status {
  color: var(--npc-muted) !important;
}
.npc-docs-status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--npc-neg);
  flex-shrink: 0;
}
.st-key-docs_back_top_btn button,
.st-key-docs_back_bottom_btn button {
  height: 36px !important;
  min-height: 36px !important;
  padding: 0 14px !important;
  border-radius: 8px !important;
  background: var(--npc-surface) !important;
  border: 1px solid var(--npc-line) !important;
  color: var(--npc-ink) !important;
  font-size: 0.86rem !important;
  font-weight: 500 !important;
  transition: background-color 140ms ease, border-color 140ms ease !important;
}
.st-key-docs_back_top_btn button:hover,
.st-key-docs_back_bottom_btn button:hover {
  background: var(--npc-surface-2) !important;
  border-color: var(--npc-muted) !important;
}
.st-key-docs_back_top_btn button:focus-visible,
.st-key-docs_back_bottom_btn button:focus-visible {
  outline: 2px solid var(--npc-accent-ink) !important;
  outline-offset: 2px !important;
}
.npc-docs-hero {
  border: 1px solid var(--npc-line);
  border-radius: 12px;
  background: var(--npc-surface);
  padding: 24px 28px;
  margin: 8px 0 24px 0;
  max-width: 100%;
  box-sizing: border-box;
}
[data-testid="stMarkdownContainer"] .npc-docs-kicker,
.npc-docs-kicker {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.78rem !important;
  font-weight: 500 !important;
  color: var(--npc-accent-ink) !important;
  margin: 0 0 8px 0 !important;
}
[data-testid="stMarkdownContainer"] .npc-docs-title,
.npc-docs-title {
  font-size: 1.75rem !important;
  font-weight: 600 !important;
  line-height: 1.2 !important;
  letter-spacing: -0.02em;
  color: var(--npc-ink) !important;
  margin: 0 0 10px 0 !important;
}
[data-testid="stMarkdownContainer"] .npc-docs-lead,
.npc-docs-lead {
  font-size: 0.96rem !important;
  line-height: 1.6 !important;
  color: var(--npc-muted) !important;
  max-width: 820px;
  margin: 0 0 16px 0 !important;
}
.npc-docs-nav {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 0;
}
[data-testid="stMarkdownContainer"] .npc-docs-nav a,
.npc-docs-nav a {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 6px 12px;
  border-radius: 8px;
  border: 1px solid var(--npc-line);
  background: var(--npc-surface-2);
  color: var(--npc-ink) !important;
  text-decoration: none !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  transition: background-color 140ms ease, border-color 140ms ease;
}
[data-testid="stMarkdownContainer"] .npc-docs-nav a:hover,
.npc-docs-nav a:hover {
  border-color: var(--npc-accent-ink);
  background: var(--npc-svg-accent-soft);
}
.npc-docs-nav-num {
  font-family: 'IBM Plex Mono', monospace;
  font-variant-numeric: tabular-nums;
  font-size: 0.76rem;
}
[data-testid="stMarkdownContainer"] .npc-docs-nav-num {
  color: var(--npc-accent-ink) !important;
}
.npc-docs-section {
  margin: 28px 0 12px 0;
  padding-top: 20px;
  border-top: 1px solid var(--npc-line);
  scroll-margin-top: 24px;
}
.npc-docs-section-first {
  margin-top: 8px;
  padding-top: 0;
  border-top: none;
}
.npc-docs-sec-head {
  display: flex;
  align-items: baseline;
  gap: 10px;
  flex-wrap: wrap;
  margin: 0 0 8px 0;
}
[data-testid="stMarkdownContainer"] .npc-docs-sec-num,
.npc-docs-sec-num {
  font-family: 'IBM Plex Mono', monospace;
  font-variant-numeric: tabular-nums;
  font-size: 0.82rem !important;
  font-weight: 600 !important;
  color: var(--npc-accent-ink) !important;
  padding: 2px 8px;
  border-radius: 6px;
  background: var(--npc-svg-accent-soft);
  border: 1px solid var(--npc-line);
}
[data-testid="stMarkdownContainer"] .npc-docs-sec-title,
.npc-docs-sec-title {
  font-size: 1.25rem !important;
  font-weight: 600 !important;
  line-height: 1.25 !important;
  letter-spacing: -0.015em;
  color: var(--npc-ink) !important;
  margin: 0 !important;
}
[data-testid="stMarkdownContainer"] .npc-docs-body,
.npc-docs-body {
  font-size: 0.92rem !important;
  line-height: 1.62 !important;
  color: var(--npc-muted) !important;
  max-width: 920px;
  margin: 0 0 14px 0 !important;
}
[data-testid="stMarkdownContainer"] .npc-docs-body strong,
[data-testid="stMarkdownContainer"] .npc-docs-body b {
  color: var(--npc-ink) !important;
  font-weight: 600;
}
[data-testid="stMarkdownContainer"] .npc-docs-body a,
.npc-docs-body a {
  color: var(--npc-accent-ink) !important;
  text-decoration: underline !important;
  text-underline-offset: 2px;
}
[data-testid="stMarkdownContainer"] .npc-docs-body code,
.npc-docs-body code,
[data-testid="stMarkdownContainer"] .npc-docs-callout-text code,
.npc-docs-callout-text code {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.82rem;
  background: var(--npc-surface) !important;
  border: 1px solid var(--npc-line);
  border-radius: 4px;
  padding: 1px 5px;
  color: var(--npc-ink) !important;
}
.npc-doc-figure {
  border: 1px solid var(--npc-line);
  border-radius: 12px;
  background: var(--npc-surface);
  padding: 16px 16px 12px 16px;
  margin: 12px 0 16px 0;
  width: 100%;
  max-width: 100%;
  box-sizing: border-box;
  overflow-x: auto;
  -webkit-overflow-scrolling: touch;
}
.npc-doc-svg {
  display: block;
  width: 100%;
  max-width: 100%;
  height: auto;
  font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}
.npc-doc-svg .mono {
  font-family: 'IBM Plex Mono', monospace;
  font-variant-numeric: tabular-nums;
}
.npc-doc-figcaption {
  display: flex;
  align-items: baseline;
  gap: 8px;
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px solid var(--npc-line);
  font-size: 0.81rem;
  line-height: 1.45;
}
[data-testid="stMarkdownContainer"] .npc-doc-figcaption,
.npc-doc-figcaption,
[data-testid="stMarkdownContainer"] .npc-doc-figcaption > span:not(.npc-doc-figtag) {
  color: var(--npc-muted) !important;
}
[data-testid="stMarkdownContainer"] .npc-doc-figtag,
.npc-doc-figtag {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.76rem !important;
  font-weight: 600 !important;
  color: var(--npc-ink) !important;
  white-space: nowrap;
}
.npc-docs-grid-3 {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin: 12px 0 16px 0;
}
.npc-docs-grid-2 {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  margin: 12px 0 16px 0;
}
.npc-docs-card {
  border: 1px solid var(--npc-line);
  border-radius: 10px;
  background: var(--npc-surface);
  padding: 14px 16px;
}
[data-testid="stMarkdownContainer"] .npc-docs-card-title,
.npc-docs-card-title {
  font-size: 0.88rem !important;
  font-weight: 600 !important;
  color: var(--npc-ink) !important;
  margin: 0 0 4px 0 !important;
}
[data-testid="stMarkdownContainer"] .npc-docs-card-text,
.npc-docs-card-text {
  font-size: 0.82rem !important;
  line-height: 1.5 !important;
  color: var(--npc-muted) !important;
  margin: 0 !important;
}
[data-testid="stMarkdownContainer"] .npc-docs-card-text strong,
.npc-docs-card-text strong {
  color: var(--npc-ink) !important;
  font-weight: 600;
}
.npc-docs-xref {
  font-size: 0.85rem;
  line-height: 1.5;
  margin: 6px 0 4px 0;
}
[data-testid="stMarkdownContainer"] .npc-docs-xref,
.npc-docs-xref {
  color: var(--npc-muted) !important;
}
[data-testid="stMarkdownContainer"] .npc-docs-xref a,
.npc-docs-xref a {
  color: var(--npc-accent-ink) !important;
  font-weight: 500;
  text-decoration: underline !important;
  text-underline-offset: 2px;
}
.npc-docs-callout {
  display: flex;
  gap: 12px;
  align-items: flex-start;
  border: 1px solid var(--npc-line);
  border-left: 3px solid var(--npc-accent-ink);
  border-radius: 8px;
  background: var(--npc-surface-2);
  padding: 14px 16px;
  margin: 14px 0 18px 0;
}
[data-testid="stMarkdownContainer"] .npc-docs-callout-title,
.npc-docs-callout-title {
  font-size: 0.88rem !important;
  font-weight: 600 !important;
  color: var(--npc-ink) !important;
  margin: 0 0 4px 0 !important;
}
[data-testid="stMarkdownContainer"] .npc-docs-callout-text,
.npc-docs-callout-text {
  font-size: 0.84rem !important;
  line-height: 1.55 !important;
  color: var(--npc-muted) !important;
  margin: 0 !important;
}
[data-testid="stMarkdownContainer"] .npc-docs-callout-text strong,
.npc-docs-callout-text strong {
  color: var(--npc-ink) !important;
  font-weight: 600;
}
@media (max-width: 760px) {
  .npc-docs-hero {
    padding: 18px 16px;
  }
  [data-testid="stMarkdownContainer"] .npc-docs-title,
  .npc-docs-title {
    font-size: 1.4rem !important;
  }
  .npc-docs-grid-3,
  .npc-docs-grid-2 {
    grid-template-columns: 1fr;
  }
  .npc-doc-figure {
    padding: 12px;
  }
  .npc-doc-svg {
    min-width: 0;
    width: 100%;
  }
}
</style>
"""

DOCS_LIGHT_VARS = """
<style>
:root {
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
}
</style>
"""


def _compact_html(markup: str) -> str:
    """Strip blank lines and leading indentation so CommonMark never parses HTML/SVG as code blocks."""
    lines = [line.strip() for line in markup.splitlines() if line.strip()]
    return "".join(lines)


def _svg_wrap(inner: str, *, width: int, height: int, aria_label: str) -> str:
    safe_label = html.escape(aria_label, quote=True)
    raw = (
        f'<svg class="npc-doc-svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{safe_label}" preserveAspectRatio="xMidYMid meet">'
        f"{inner}</svg>"
    )
    return _compact_html(raw)


def _figure_card(svg: str, fig_label: str, caption: str) -> str:
    return _compact_html(
        f'<div class="npc-doc-figure">{svg}'
        f'<div class="npc-doc-figcaption">'
        f'<span class="npc-doc-figtag">{html.escape(fig_label)}</span>'
        f'<span>{html.escape(caption)}</span>'
        f'</div></div>'
    )


def _arrow_marker_def(marker_id: str, color: str = "var(--npc-muted)") -> str:
    return (
        f'<marker id="{marker_id}" viewBox="0 0 10 10" refX="8.5" refY="5" '
        f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{color}"/>'
        f'</marker>'
    )


@lru_cache(maxsize=8)
def _load_doc_asset_data_uri(filename: str) -> str:
    """Load a local PNG asset from ``ui/assets/docs`` as an offline base64 data URI."""
    data = (_ASSETS_DIR / filename).read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_pipeline_overview_svg() -> str:
    """Figure 1: End-to-end NPC detection pipeline overview."""
    defs = (
        "<defs>"
        + _arrow_marker_def("doc-f1-arr", "var(--npc-muted)")
        + _arrow_marker_def("doc-f1-arr-acc", "var(--npc-accent-ink)")
        + "</defs>"
    )
    cards = [
        (
            24,
            "Stage 1",
            "Input & Ranking",
            "var(--npc-svg-card)",
            "var(--npc-line)",
            "var(--npc-muted)",
            [
                "NIfTI / DICOM / ZIP",
                "PACS (Orthanc, DIMSE,",
                "DICOMweb) auto-pull",
                "DIXON Water extract",
                "T2w-fs tag ranking",
            ],
            "Axial pre-contrast",
        ),
        (
            242,
            "Stage 2",
            "Normalise",
            "var(--npc-svg-card)",
            "var(--npc-line)",
            "var(--npc-muted)",
            [
                "Nyul intensity",
                "standardisation",
                "Huang tissue mask",
                "RAS+ resample to",
                "0.45 × 0.45 × 4.0 mm",
            ],
            "Standardised 3D MRI",
        ),
        (
            460,
            "Stage 3",
            "Localise",
            "var(--npc-svg-card)",
            "var(--npc-line)",
            "var(--npc-cyan)",
            [
                "UNetLocTexHistDeeper",
                "1. Coarse pass",
                "2. Grow / dilate",
                "3. Fine contour",
                "Tumour-centred crop",
            ],
            "320 × 320 × 25 ROI",
        ),
        (
            678,
            "Stage 4",
            "Discriminate",
            "var(--npc-svg-accent-soft)",
            "var(--npc-accent-ink)",
            "var(--npc-accent-ink)",
            [
                "rAIdiologist network",
                "SWRAN_Block 2.5D CNN",
                "8×8×24 = 1,536 patches",
                "+ 1 [CLS] query token",
                "20-layer Transformer",
            ],
            "Logit + 20-layer attn",
        ),
        (
            896,
            "Stage 5",
            "Viewer & Report",
            "var(--npc-svg-card)",
            "var(--npc-line)",
            "var(--npc-neg)",
            [
                "Score vs 50% cutoff",
                "60 fps Canvas2D PACS",
                "viewer & W/L controls",
                "PDF / NIfTI / ZIP export",
                "Opt-in DICOM write-back",
            ],
            "Screening review",
        ),
    ]

    parts = [
        defs,
        '<rect x="0" y="0" width="1120" height="330" rx="8" fill="var(--npc-bg)" fill-opacity="0.35"/>',
        '<text x="24" y="34" fill="var(--npc-ink)" font-size="15" font-weight="600">End-to-end clinical screening pipeline</text>',
        '<text x="1096" y="34" text-anchor="end" class="mono" fill="var(--npc-muted)" font-size="11.5">T2w-fs axial MRI · single case or batch</text>',
    ]

    card_y = 54
    card_w = 196
    card_h = 202
    for idx, (x, stage_num, title, bg, stroke, accent_bar, bullets, foot) in enumerate(cards):
        parts.append(
            f'<rect x="{x}" y="{card_y}" width="{card_w}" height="{card_h}" rx="10" '
            f'fill="{bg}" stroke="{stroke}" stroke-width="1.25"/>'
        )
        parts.append(f'<rect x="{x + 14}" y="{card_y + 14}" width="26" height="3.5" rx="2" fill="{accent_bar}"/>')
        parts.append(
            f'<text x="{x + 14}" y="{card_y + 34}" class="mono" fill="var(--npc-muted)" font-size="11">{stage_num}</text>'
        )
        parts.append(
            f'<text x="{x + 14}" y="{card_y + 56}" fill="var(--npc-ink)" font-size="14.5" font-weight="600">{html.escape(title)}</text>'
        )
        parts.append(
            f'<line x1="{x + 14}" y1="{card_y + 68}" x2="{x + card_w - 14}" y2="{card_y + 68}" '
            f'stroke="var(--npc-line)" stroke-width="1"/>'
        )
        for bi, line in enumerate(bullets):
            by = card_y + 88 + bi * 17
            parts.append(
                f'<text x="{x + 14}" y="{by}" fill="var(--npc-muted)" font-size="11.5">{html.escape(line)}</text>'
            )
        parts.append(
            f'<rect x="{x + 12}" y="{card_y + card_h - 32}" width="{card_w - 24}" height="22" rx="5" '
            f'fill="var(--npc-surface-2)" stroke="var(--npc-line)" stroke-width="0.9"/>'
        )
        parts.append(
            f'<text x="{x + card_w / 2:.1f}" y="{card_y + card_h - 17}" text-anchor="middle" '
            f'class="mono" fill="var(--npc-ink)" font-size="10.8" font-weight="500">{html.escape(foot)}</text>'
        )
        if idx < len(cards) - 1:
            ax1 = x + card_w + 2
            ax2 = cards[idx + 1][0] - 3
            ay = card_y + card_h / 2
            m_id = "doc-f1-arr-acc" if idx == 2 else "doc-f1-arr"
            a_col = "var(--npc-accent-ink)" if idx == 2 else "var(--npc-muted)"
            parts.append(
                f'<line x1="{ax1}" y1="{ay:.1f}" x2="{ax2}" y2="{ay:.1f}" '
                f'stroke="{a_col}" stroke-width="1.6" marker-end="url(#{m_id})"/>'
            )

    parts.append(
        '<rect x="24" y="274" width="1072" height="38" rx="8" '
        'fill="var(--npc-surface-2)" stroke="var(--npc-line)" stroke-width="1"/>'
    )
    infra = [
        (44, "SHA-256 content-addressable cache (disk preprocess + LRU result)"),
        (518, "Ephemeral PACS staging & PHI-redacted logs"),
        (868, "100% offline clinical viewer"),
    ]
    for ix, label in infra:
        parts.append(f'<circle cx="{ix}" cy="293" r="3.5" fill="var(--npc-accent-ink)"/>')
        parts.append(
            f'<text x="{ix + 11}" y="297" fill="var(--npc-muted)" font-size="11.5" font-weight="500">{html.escape(label)}</text>'
        )
    parts.append('<line x1="496" y1="283" x2="496" y2="303" stroke="var(--npc-line)" stroke-width="1"/>')
    parts.append('<line x1="846" y1="283" x2="846" y2="303" stroke="var(--npc-line)" stroke-width="1"/>')

    return _svg_wrap(
        "".join(parts),
        width=1120,
        height=330,
        aria_label=(
            "Five-stage NPC detection pipeline: Input and DICOM tag ranking, "
            "Nyul and spatial normalisation, 3-stage tumour localisation, "
            "rAIdiologist CNN and 20-layer Transformer discrimination with a single CLS token, "
            "and PACS viewer and reporting."
        ),
    )


def build_preprocess_localise_svg() -> str:
    """Figure 2: Intensity/spatial normalisation and 3-stage tumour localisation."""
    defs = (
        "<defs>"
        + _arrow_marker_def("doc-f2-arr", "var(--npc-muted)")
        + _arrow_marker_def("doc-f2-arr-cyan", "var(--npc-cyan)")
        + "</defs>"
    )
    parts = [
        defs,
        '<rect x="0" y="0" width="1120" height="390" rx="8" fill="var(--npc-bg)" fill-opacity="0.35"/>',
        # Left Panel: Normalisation
        '<rect x="24" y="20" width="448" height="350" rx="10" fill="var(--npc-svg-card)" stroke="var(--npc-line)" stroke-width="1.25"/>',
        '<text x="44" y="48" class="mono" fill="var(--npc-accent-ink)" font-size="11" font-weight="500">Part A</text>',
        '<text x="44" y="70" fill="var(--npc-ink)" font-size="15" font-weight="600">Intensity &amp; spatial normalisation</text>',
        # Histogram sub-box
        '<rect x="44" y="88" width="408" height="148" rx="8" fill="var(--npc-svg-card-alt)" stroke="var(--npc-line)" stroke-width="1"/>',
        '<text x="58" y="108" fill="var(--npc-ink)" font-size="12" font-weight="600">Nyul histogram alignment</text>',
        '<text x="438" y="108" text-anchor="end" class="mono" fill="var(--npc-muted)" font-size="10.5">DICOM always normalised</text>',
        # Gridlines
        '<line x1="64" y1="192" x2="432" y2="192" stroke="var(--npc-svg-grid)" stroke-width="1"/>',
        '<line x1="64" y1="158" x2="432" y2="158" stroke="var(--npc-svg-grid)" stroke-width="0.8" stroke-dasharray="3 4"/>',
        '<line x1="64" y1="124" x2="432" y2="124" stroke="var(--npc-svg-grid)" stroke-width="0.8" stroke-dasharray="3 4"/>',
        # Landmark ticks (P10..P90)
        '<line x1="126" y1="116" x2="126" y2="196" stroke="var(--npc-muted)" stroke-width="0.8" stroke-dasharray="2 3" opacity="0.55"/>',
        '<line x1="210" y1="116" x2="210" y2="196" stroke="var(--npc-muted)" stroke-width="0.8" stroke-dasharray="2 3" opacity="0.55"/>',
        '<line x1="296" y1="116" x2="296" y2="196" stroke="var(--npc-muted)" stroke-width="0.8" stroke-dasharray="2 3" opacity="0.55"/>',
        '<line x1="378" y1="116" x2="378" y2="196" stroke="var(--npc-muted)" stroke-width="0.8" stroke-dasharray="2 3" opacity="0.55"/>',
        # Raw scanner curves (muted)
        '<path d="M 64 191 C 88 190, 102 138, 128 136 C 154 134, 172 180, 206 184 C 242 188, 290 190, 430 191" fill="none" stroke="var(--npc-muted)" stroke-width="1.4" stroke-dasharray="5 3" opacity="0.65"/>',
        '<path d="M 64 191 C 165 190, 215 178, 252 150 C 288 122, 326 130, 358 170 C 382 188, 408 190, 430 191" fill="none" stroke="var(--npc-muted)" stroke-width="1.4" stroke-dasharray="3 3" opacity="0.55"/>',
        '<path d="M 64 191 C 110 189, 148 152, 182 146 C 216 140, 240 164, 274 176 C 318 188, 370 190, 430 191" fill="none" stroke="var(--npc-muted)" stroke-width="1.3" opacity="0.45"/>',
        # Standardised Nyul curve (violet accent)
        '<path d="M 64 191 C 102 190, 134 140, 172 130 C 204 122, 232 136, 266 144 C 304 154, 336 134, 368 164 C 392 186, 412 190, 430 191" fill="var(--npc-svg-accent-soft)" fill-opacity="0.55" stroke="var(--npc-accent-ink)" stroke-width="2.4"/>',
        '<text x="126" y="208" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10.2">P10</text>',
        '<text x="210" y="208" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10.2">P30</text>',
        '<text x="296" y="208" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10.2">P70</text>',
        '<text x="378" y="208" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10.2">P90</text>',
        # Legend strip inside histogram
        '<line x1="58" y1="223" x2="78" y2="223" stroke="var(--npc-muted)" stroke-width="1.4" stroke-dasharray="4 2"/>',
        '<text x="84" y="226" fill="var(--npc-muted)" font-size="10.2">Raw multi-vendor scans</text>',
        '<line x1="234" y1="223" x2="254" y2="223" stroke="var(--npc-accent-ink)" stroke-width="2.2"/>',
        '<text x="260" y="226" fill="var(--npc-ink)" font-size="10.2" font-weight="500">Nyul reference scale</text>',
        # Spatial voxel box
        '<rect x="44" y="252" width="408" height="98" rx="8" fill="var(--npc-svg-card-alt)" stroke="var(--npc-line)" stroke-width="1"/>',
        '<text x="58" y="272" fill="var(--npc-ink)" font-size="12" font-weight="600">RAS+ canonical spatial resampling &amp; tissue mask</text>',
        '<rect x="56" y="286" width="66" height="44" rx="4" fill="var(--npc-surface)" stroke="var(--npc-muted)" stroke-width="1.2" stroke-dasharray="4 3"/>',
        '<text x="89" y="305" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="9.8">Variable</text>',
        '<text x="89" y="320" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="9.6">spacing</text>',
        '<line x1="126" y1="308" x2="152" y2="308" stroke="var(--npc-muted)" stroke-width="1.4" marker-end="url(#doc-f2-arr)"/>',
        '<rect x="156" y="286" width="132" height="44" rx="5" fill="var(--npc-svg-accent-soft)" stroke="var(--npc-accent-ink)" stroke-width="1.4"/>',
        '<text x="222" y="305" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="11" font-weight="600">0.45 × 0.45 × 4.0</text>',
        '<text x="222" y="320" text-anchor="middle" class="mono" fill="var(--npc-accent-ink)" font-size="10">mm · RAS+ grid</text>',
        '<line x1="292" y1="308" x2="318" y2="308" stroke="var(--npc-muted)" stroke-width="1.4" marker-end="url(#doc-f2-arr)"/>',
        '<rect x="322" y="286" width="118" height="44" rx="5" fill="var(--npc-surface)" stroke="var(--npc-line)" stroke-width="1.2"/>',
        '<text x="381" y="305" text-anchor="middle" fill="var(--npc-ink)" font-size="11" font-weight="600">Huang mask</text>',
        '<text x="381" y="320" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="9.8">foreground &gt; 0</text>',
        # Right Panel: 3-stage Localisation
        '<rect x="492" y="20" width="604" height="350" rx="10" fill="var(--npc-svg-card)" stroke="var(--npc-line)" stroke-width="1.25"/>',
        '<text x="512" y="48" class="mono" fill="var(--npc-cyan)" font-size="11" font-weight="500">Part B</text>',
        '<text x="1076" y="48" text-anchor="end" class="mono" fill="var(--npc-muted)" font-size="10.8">128×128×1 + 128-bin hist</text>',
        '<text x="512" y="70" fill="var(--npc-ink)" font-size="15" font-weight="600">3-stage tumour localisation (UNetLocTexHistDeeper)</text>',
    ]

    stage_specs = [
        (512, "1 · Coarse", "Broad probability", "coarse"),
        (706, "2 · Grow / Dilate", "3D binary dilation", "dilate"),
        (900, "3 · Fine", "Refined contour", "fine"),
    ]
    for idx, (sx, stitle, ssub, mode) in enumerate(stage_specs):
        parts.append(
            f'<rect x="{sx}" y="90" width="174" height="172" rx="8" fill="var(--npc-svg-card-alt)" stroke="var(--npc-line)" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{sx + 87}" y="110" text-anchor="middle" fill="var(--npc-ink)" font-size="12" font-weight="600">{stitle}</text>'
        )
        cx, cy = sx + 87, 178
        parts.append(
            f'<ellipse cx="{cx}" cy="{cy}" rx="58" ry="48" fill="var(--npc-svg-mri-bg)" stroke="var(--npc-svg-mri-hi)" stroke-width="1.4"/>'
        )
        parts.append(
            f'<path d="M {cx - 26} {cy - 8} Q {cx} {cy - 22} {cx + 26} {cy - 8} L {cx + 18} {cy + 14} Q {cx} {cy + 6} {cx - 18} {cy + 14} z" '
            f'fill="var(--npc-bg)" fill-opacity="0.72" stroke="var(--npc-svg-mri-mid)" stroke-width="1"/>'
        )
        parts.append(
            f'<ellipse cx="{cx}" cy="{cy - 24}" rx="18" ry="8" fill="var(--npc-svg-mri-mid)" opacity="0.55"/>'
        )
        if mode == "coarse":
            parts.append(
                f'<ellipse cx="{cx + 16}" cy="{cy + 4}" rx="28" ry="20" fill="var(--npc-warn)" fill-opacity="0.22" '
                f'stroke="var(--npc-warn)" stroke-width="1.6" stroke-dasharray="4 3"/>'
            )
            parts.append(
                f'<ellipse cx="{cx + 14}" cy="{cy + 2}" rx="14" ry="10" fill="var(--npc-warn)" fill-opacity="0.32"/>'
            )
        elif mode == "dilate":
            parts.append(
                f'<ellipse cx="{cx + 14}" cy="{cy + 3}" rx="34" ry="25" fill="var(--npc-svg-accent-soft)" fill-opacity="0.65" '
                f'stroke="var(--npc-accent-ink)" stroke-width="1.8" stroke-dasharray="5 3"/>'
            )
            parts.append(
                f'<ellipse cx="{cx + 14}" cy="{cy + 2}" rx="19" ry="14" fill="var(--npc-accent)" fill-opacity="0.25" '
                f'stroke="var(--npc-accent-ink)" stroke-width="1.2"/>'
            )
        else:
            parts.append(
                f'<path d="M {cx + 2} {cy - 4} C {cx + 8} {cy - 12}, {cx + 26} {cy - 9}, {cx + 28} {cy + 2} '
                f'C {cx + 30} {cy + 13}, {cx + 16} {cy + 16}, {cx + 6} {cy + 10} C {cx} {cy + 6}, {cx - 2} {cy + 1}, {cx + 2} {cy - 4} z" '
                f'fill="var(--npc-svg-cyan-soft)" fill-opacity="0.55" stroke="var(--npc-cyan)" stroke-width="2.2"/>'
            )
            parts.append(
                f'<line x1="{cx + 14}" y1="{cy - 28}" x2="{cx + 14}" y2="{cy + 30}" stroke="var(--npc-cyan)" stroke-width="0.9" stroke-dasharray="2 3" opacity="0.7"/>'
            )
            parts.append(
                f'<line x1="{cx - 18}" y1="{cy + 2}" x2="{cx + 42}" y2="{cy + 2}" stroke="var(--npc-cyan)" stroke-width="0.9" stroke-dasharray="2 3" opacity="0.7"/>'
            )
        parts.append(
            f'<text x="{sx + 87}" y="248" text-anchor="middle" fill="var(--npc-muted)" font-size="11">{ssub}</text>'
        )
        if idx < 2:
            parts.append(
                f'<line x1="{sx + 176}" y1="176" x2="{sx + 191}" y2="176" stroke="var(--npc-muted)" stroke-width="1.6" marker-end="url(#doc-f2-arr)"/>'
            )

    parts.append(
        '<line x1="987" y1="264" x2="987" y2="281" stroke="var(--npc-cyan)" stroke-width="1.6" marker-end="url(#doc-f2-arr-cyan)"/>'
    )
    parts.append(
        '<rect x="512" y="284" width="562" height="66" rx="8" fill="var(--npc-svg-cyan-soft)" stroke="var(--npc-cyan)" stroke-width="1.25"/>'
    )
    parts.append(
        '<rect x="526" y="297" width="204" height="40" rx="6" fill="var(--npc-surface)" stroke="var(--npc-line)" stroke-width="1"/>'
    )
    parts.append(
        '<text x="628" y="314" text-anchor="middle" fill="var(--npc-muted)" font-size="10.8">If localisation is skipped</text>'
    )
    parts.append(
        '<text x="628" y="329" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="10.5">Centre-crop · no contour</text>'
    )
    parts.append(
        '<text x="752" y="309" fill="var(--npc-ink)" font-size="13" font-weight="600">Tumour-centred ROI crop</text>'
    )
    parts.append(
        '<text x="752" y="330" class="mono" fill="var(--npc-ink)" font-size="11">320 × 320 × 25 · 144 × 144 × 100 mm</text>'
    )

    return _svg_wrap(
        "".join(parts),
        width=1120,
        height=390,
        aria_label=(
            "Part A shows Nyul piecewise-linear intensity normalisation and spatial resampling "
            "to 0.45 by 0.45 by 4.0 mm RAS+ with a Huang tissue mask. Part B shows 3-stage "
            "coarse, grow/dilate, and fine UNetLocTexHistDeeper tumour localisation cropping "
            "to 320 by 320 by 25 voxels."
        ),
    )


def build_discrimination_decision_svg() -> str:
    """Figure 3: Core screening decision forward pass (single [CLS] token, no mirror inset)."""
    defs = (
        "<defs>"
        + _arrow_marker_def("doc-f3-arr", "var(--npc-muted)")
        + _arrow_marker_def("doc-f3-arr-acc", "var(--npc-accent-ink)")
        + _arrow_marker_def("doc-f3-arr-cyan", "var(--npc-cyan)")
        + "</defs>"
    )
    parts = [
        defs,
        '<rect x="0" y="0" width="1120" height="356" rx="8" fill="var(--npc-bg)" fill-opacity="0.35"/>',
        '<text x="24" y="32" fill="var(--npc-ink)" font-size="15" font-weight="600">rAIdiologist discrimination forward pass</text>',
        '<text x="1096" y="32" text-anchor="end" class="mono" fill="var(--npc-accent-ink)" font-size="11.2">1 [CLS] + 1,536 patch tokens = 1,537 total</text>',
        # Box 1: ROI Volume
        '<rect x="24" y="64" width="144" height="202" rx="10" fill="var(--npc-svg-card)" stroke="var(--npc-line)" stroke-width="1.25"/>',
        '<text x="96" y="88" text-anchor="middle" fill="var(--npc-ink)" font-size="13" font-weight="600">ROI volume</text>',
        '<rect x="52" y="106" width="68" height="68" rx="4" fill="var(--npc-svg-mri-bg)" stroke="var(--npc-svg-mri-hi)" stroke-width="1" opacity="0.55"/>',
        '<rect x="60" y="114" width="68" height="68" rx="4" fill="var(--npc-svg-mri-mid)" stroke="var(--npc-svg-mri-hi)" stroke-width="1" opacity="0.72"/>',
        '<rect x="68" y="122" width="68" height="68" rx="4" fill="var(--npc-svg-mri-bg)" stroke="var(--npc-cyan)" stroke-width="1.4"/>',
        '<ellipse cx="102" cy="156" rx="22" ry="18" fill="var(--npc-svg-mri-hi)" fill-opacity="0.45"/>',
        '<circle cx="110" cy="158" r="7" fill="var(--npc-svg-cyan-soft)" stroke="var(--npc-cyan)" stroke-width="1.3"/>',
        '<text x="96" y="216" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="11.5" font-weight="600">320 × 320 × 25</text>',
        '<text x="96" y="234" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10.5">24 active slices</text>',
        '<text x="96" y="249" text-anchor="middle" fill="var(--npc-muted)" font-size="10.5">encoded by CNN</text>',
        # Arrow 1 -> 2
        '<line x1="170" y1="165" x2="196" y2="165" stroke="var(--npc-muted)" stroke-width="1.6" marker-end="url(#doc-f3-arr)"/>',
        # Box 2: SWRAN_Block
        '<rect x="199" y="64" width="194" height="202" rx="10" fill="var(--npc-svg-card)" stroke="var(--npc-line)" stroke-width="1.25"/>',
        '<text x="296" y="88" text-anchor="middle" fill="var(--npc-ink)" font-size="13" font-weight="600">SWRAN_Block</text>',
        '<text x="296" y="105" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10.5">2.5D CNN encoder</text>',
        '<rect x="215" y="118" width="162" height="28" rx="5" fill="var(--npc-svg-card-alt)" stroke="var(--npc-line)" stroke-width="1"/>',
        '<text x="296" y="136" text-anchor="middle" fill="var(--npc-ink)" font-size="11">5 stride-2 pools (32 px)</text>',
        '<rect x="215" y="152" width="162" height="28" rx="5" fill="var(--npc-svg-card-alt)" stroke="var(--npc-line)" stroke-width="1"/>',
        '<text x="296" y="170" text-anchor="middle" fill="var(--npc-ink)" font-size="11">Slice-wise attention gate</text>',
        '<rect x="215" y="186" width="162" height="32" rx="5" fill="var(--npc-svg-accent-soft)" stroke="var(--npc-accent-ink)" stroke-width="1.1"/>',
        '<text x="296" y="206" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="11" font-weight="600">AdaptiveMaxPool 8×8</text>',
        '<text x="296" y="238" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="11">8 × 8 × 24 = 1,536</text>',
        '<text x="296" y="253" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10.4">2,048-d patch vectors</text>',
        # Arrow 2 -> 3
        '<line x1="395" y1="165" x2="421" y2="165" stroke="var(--npc-accent-ink)" stroke-width="1.6" marker-end="url(#doc-f3-arr-acc)"/>',
        # Box 3: Single [CLS] + 1,536 patch tokens
        '<rect x="424" y="64" width="212" height="202" rx="10" fill="var(--npc-svg-card)" stroke="var(--npc-accent-ink)" stroke-width="1.4"/>',
        '<text x="530" y="88" text-anchor="middle" fill="var(--npc-ink)" font-size="13" font-weight="600">Token sequence</text>',
        '<text x="530" y="105" text-anchor="middle" class="mono" fill="var(--npc-accent-ink)" font-size="10.5">LayerNorm + Sinusoidal PE</text>',
        '<rect x="440" y="122" width="44" height="58" rx="6" fill="var(--npc-accent)" stroke="var(--npc-accent-ink)" stroke-width="1.2"/>',
        '<text x="462" y="149" text-anchor="middle" class="mono" fill="#FFFFFF" font-size="11" font-weight="600">[CLS]</text>',
        '<text x="462" y="166" text-anchor="middle" class="mono" fill="#FFFFFF" font-size="10">1 tok</text>',
        '<text x="494" y="156" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="14" font-weight="600">+</text>',
        '<rect x="504" y="122" width="116" height="58" rx="6" fill="var(--npc-svg-card-alt)" stroke="var(--npc-line)" stroke-width="1"/>',
    ]
    for ti in range(4):
        tx = 511 + ti * 26
        parts.append(
            f'<rect x="{tx}" y="130" width="21" height="28" rx="3" fill="var(--npc-surface-2)" stroke="var(--npc-muted)" stroke-width="0.9"/>'
        )
    parts.extend([
        '<text x="562" y="172" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="10.4" font-weight="500">p₁ · p₂ ··· p₁₅₃₆</text>',
        '<rect x="440" y="194" width="180" height="26" rx="5" fill="var(--npc-svg-accent-soft)"/>',
        '<text x="530" y="211" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="11" font-weight="600">(1 + 1,536) × 2,048</text>',
        '<text x="530" y="238" text-anchor="middle" fill="var(--npc-muted)" font-size="10.8">Single [CLS] query aggregates</text>',
        '<text x="530" y="253" text-anchor="middle" fill="var(--npc-muted)" font-size="10.8">evidence across all 24 slices</text>',
        # Arrow 3 -> 4
        '<line x1="638" y1="165" x2="664" y2="165" stroke="var(--npc-accent-ink)" stroke-width="1.6" marker-end="url(#doc-f3-arr-acc)"/>',
        # Box 4: 20-Layer Transformer Encoder
        '<rect x="667" y="64" width="206" height="202" rx="10" fill="var(--npc-svg-accent-soft)" stroke="var(--npc-accent-ink)" stroke-width="1.4"/>',
        '<text x="770" y="88" text-anchor="middle" fill="var(--npc-ink)" font-size="13" font-weight="600">Transformer encoder</text>',
        '<text x="770" y="105" text-anchor="middle" class="mono" fill="var(--npc-accent-ink)" font-size="10.5">20 stacked layers</text>',
        '<rect x="691" y="120" width="166" height="44" rx="6" fill="var(--npc-surface)" stroke="var(--npc-line)" stroke-width="1" opacity="0.65"/>',
        '<rect x="685" y="128" width="166" height="44" rx="6" fill="var(--npc-surface)" stroke="var(--npc-line)" stroke-width="1" opacity="0.82"/>',
        '<rect x="679" y="136" width="174" height="58" rx="6" fill="var(--npc-svg-card)" stroke="var(--npc-accent-ink)" stroke-width="1.3"/>',
        '<text x="766" y="159" text-anchor="middle" fill="var(--npc-ink)" font-size="11.2" font-weight="600">Multi-head self-attention</text>',
        '<text x="766" y="177" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10">32 heads · Norm + FFN</text>',
        '<text x="770" y="216" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="11.2" font-weight="600">d_model = 2,048</text>',
        '<text x="770" y="233" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10.5">dim_ff = 2,048 · 20 layers</text>',
        '<text x="770" y="251" text-anchor="middle" class="mono" fill="var(--npc-cyan)" font-size="10.5" font-weight="500">[CLS] → patch weights saved</text>',
        # Downward branch to Section 4
        '<line x1="770" y1="268" x2="770" y2="299" stroke="var(--npc-cyan)" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#doc-f3-arr-cyan)"/>',
        '<rect x="652" y="302" width="236" height="32" rx="6" fill="var(--npc-svg-cyan-soft)" stroke="var(--npc-cyan)" stroke-width="1.1"/>',
        '<text x="770" y="322" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="10.8" font-weight="600">20 × 1,536 weights → Section 04</text>',
        # Arrow 4 -> 5
        '<line x1="875" y1="165" x2="901" y2="165" stroke="var(--npc-accent-ink)" stroke-width="1.6" marker-end="url(#doc-f3-arr-acc)"/>',
        # Box 5: Readout & Probability Gauge
        '<rect x="904" y="64" width="192" height="202" rx="10" fill="var(--npc-svg-card)" stroke="var(--npc-line)" stroke-width="1.25"/>',
        '<text x="1000" y="88" text-anchor="middle" fill="var(--npc-ink)" font-size="13" font-weight="600">Readout &amp; decision</text>',
        '<rect x="920" y="104" width="160" height="44" rx="6" fill="var(--npc-svg-card-alt)" stroke="var(--npc-line)" stroke-width="1"/>',
        '<text x="1000" y="122" text-anchor="middle" fill="var(--npc-ink)" font-size="11" font-weight="500">Final [CLS] → Linear</text>',
        '<text x="1000" y="139" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10.6">p = sigmoid(z)</text>',
        '<text x="1000" y="170" text-anchor="middle" fill="var(--npc-ink)" font-size="11" font-weight="600">Malignancy probability</text>',
        '<rect x="922" y="180" width="78" height="14" rx="4" fill="var(--npc-svg-neg-soft)"/>',
        '<rect x="1000" y="180" width="78" height="14" rx="4" fill="var(--npc-svg-pos-soft)"/>',
        '<rect x="984" y="178" width="32" height="18" fill="var(--npc-warn)" fill-opacity="0.28" stroke="var(--npc-warn)" stroke-width="1" stroke-dasharray="2 2"/>',
        '<line x1="1000" y1="175" x2="1000" y2="199" stroke="var(--npc-ink)" stroke-width="2"/>',
        '<text x="922" y="211" class="mono" fill="var(--npc-neg)" font-size="10" font-weight="600">0%</text>',
        '<text x="1000" y="211" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="10" font-weight="600">50%</text>',
        '<text x="1078" y="211" text-anchor="end" class="mono" fill="var(--npc-pos)" font-size="10" font-weight="600">100%</text>',
        '<text x="955" y="229" text-anchor="middle" fill="var(--npc-neg)" font-size="10">Not susp.</text>',
        '<text x="1045" y="229" text-anchor="middle" fill="var(--npc-pos)" font-size="10">Suspicious</text>',
        '<text x="1000" y="250" text-anchor="middle" fill="var(--npc-warn)" font-size="10.2" font-weight="500">40–60% borderline band</text>',
    ])

    return _svg_wrap(
        "".join(parts),
        width=1120,
        height=356,
        aria_label=(
            "rAIdiologist core forward pass: 320 by 320 by 25 ROI volume encoded by SWRAN_Block 2.5D CNN "
            "and AdaptiveMaxPool 8 by 8 into 1,536 patch vectors, prepended with a single CLS query token "
            "for 1,537 tokens total, processed by a 20-layer Transformer Encoder with d_model 2048 and 32 heads, "
            "and mapped via LayerNorm and Linear readout with sigmoid to malignancy probability versus a 50 percent "
            "threshold, with a dashed branch saving 20 by 1,536 CLS-to-patch attention weights for Section 04."
        ),
    )


def _mini_slice_heatmap(
    ox: float,
    oy: float,
    size: float,
    hot_intensity: float,
    shift_y: float = 0.0,
) -> str:
    """Draw one 8x8 patch grid card with warm nasopharyngeal attention squares."""
    cell = size / 8.0
    out = [
        f'<rect x="{ox:.1f}" y="{oy:.1f}" width="{size:.1f}" height="{size:.1f}" rx="4" '
        f'fill="#121621" stroke="var(--npc-line)" stroke-width="1"/>'
    ]
    # Soft nasopharyngeal hotspot centered around patch (4.6, 3.6 + shift_y)
    hx, hy = 4.6, 3.7 + shift_y
    for r in range(8):
        for c in range(8):
            dist2 = (c - hx) ** 2 + (r - hy) ** 2
            if dist2 < 0.7:
                fill = "#EF4444"
                op = 0.92 * hot_intensity
            elif dist2 < 2.2:
                fill = "#F97316"
                op = 0.78 * hot_intensity
            elif dist2 < 4.5:
                fill = "#EAB308"
                op = 0.48 * hot_intensity
            elif dist2 < 8.0:
                fill = "#22C55E"
                op = 0.25 * hot_intensity
            else:
                fill = "#1E293B"
                op = 0.65
            if op < 0.08:
                continue
            out.append(
                f'<rect x="{ox + c * cell + 1.0:.1f}" y="{oy + r * cell + 1.0:.1f}" '
                f'width="{cell - 2.0:.1f}" height="{cell - 2.0:.1f}" rx="1.4" '
                f'fill="{fill}" fill-opacity="{op:.2f}"/>'
            )
    return "".join(out)


def build_attention_pipeline_svg() -> str:
    """Figure 4: Visually rich attention map construction anchored to Fig 3's Transformer block."""
    defs = (
        "<defs>"
        + _arrow_marker_def("doc-f4-arr", "var(--npc-muted)")
        + _arrow_marker_def("doc-f4-arr-acc", "var(--npc-accent-ink)")
        + _arrow_marker_def("doc-f4-arr-cyan", "var(--npc-cyan)")
        + '<radialGradient id="doc-f4-hot" cx="58%" cy="49%" r="36%">'
          '<stop offset="0%" stop-color="#EF4444" stop-opacity="0.92"/>'
          '<stop offset="32%" stop-color="#F97316" stop-opacity="0.72"/>'
          '<stop offset="60%" stop-color="#EAB308" stop-opacity="0.42"/>'
          '<stop offset="82%" stop-color="#06B6D4" stop-opacity="0.16"/>'
          '<stop offset="100%" stop-color="#0B0D11" stop-opacity="0"/>'
          '</radialGradient>'
        + '<linearGradient id="doc-f4-turbo" x1="0%" y1="0%" x2="100%" y2="0%">'
          '<stop offset="0%" stop-color="#30123B"/><stop offset="22%" stop-color="#4145AB"/>'
          '<stop offset="45%" stop-color="#28BBEC"/><stop offset="65%" stop-color="#A4FC3C"/>'
          '<stop offset="82%" stop-color="#FB8022"/><stop offset="100%" stop-color="#7A0403"/>'
          '</linearGradient>'
        + '<linearGradient id="doc-f4-inferno" x1="0%" y1="0%" x2="100%" y2="0%">'
          '<stop offset="0%" stop-color="#000004"/><stop offset="25%" stop-color="#420A68"/>'
          '<stop offset="50%" stop-color="#932667"/><stop offset="75%" stop-color="#DD513A"/>'
          '<stop offset="100%" stop-color="#FCFFA4"/>'
          '</linearGradient>'
        + '<linearGradient id="doc-f4-jet" x1="0%" y1="0%" x2="100%" y2="0%">'
          '<stop offset="0%" stop-color="#000080"/><stop offset="25%" stop-color="#0066FF"/>'
          '<stop offset="50%" stop-color="#00FF88"/><stop offset="75%" stop-color="#FFEE00"/>'
          '<stop offset="100%" stop-color="#AA0000"/>'
          '</linearGradient>'
        + "</defs>"
    )

    parts = [
        defs,
        '<rect x="0" y="0" width="1120" height="416" rx="8" fill="var(--npc-bg)" fill-opacity="0.35"/>',
        '<text x="24" y="32" fill="var(--npc-ink)" font-size="15" font-weight="600">Building the self-attention map from Fig 3&rsquo;s Transformer block</text>',
        '<text x="1096" y="32" text-anchor="end" class="mono" fill="var(--npc-muted)" font-size="11">Relative within-case focus · independent of score</text>',
        # =========================================================================
        # Stage 1: Anchor — Exact Transformer block motif from Fig 3
        # =========================================================================
        '<rect x="24" y="54" width="218" height="284" rx="10" fill="var(--npc-svg-accent-soft)" stroke="var(--npc-accent-ink)" stroke-width="1.5"/>',
        '<rect x="38" y="68" width="190" height="24" rx="5" fill="var(--npc-surface)" stroke="var(--npc-accent-ink)" stroke-width="1"/>',
        '<text x="133" y="84" text-anchor="middle" class="mono" fill="var(--npc-accent-ink)" font-size="10.2" font-weight="600">Transformer block (from Fig 3)</text>',
        # Stacked violet encoder plates matching Fig 3
        '<rect x="56" y="108" width="166" height="52" rx="6" fill="var(--npc-surface)" stroke="var(--npc-line)" stroke-width="1" opacity="0.62"/>',
        '<rect x="50" y="116" width="166" height="52" rx="6" fill="var(--npc-surface)" stroke="var(--npc-line)" stroke-width="1" opacity="0.82"/>',
        '<rect x="44" y="124" width="174" height="66" rx="6" fill="var(--npc-svg-card)" stroke="var(--npc-accent-ink)" stroke-width="1.35"/>',
        '<text x="131" y="148" text-anchor="middle" fill="var(--npc-ink)" font-size="11.5" font-weight="600">Multi-head self-attention</text>',
        '<text x="131" y="166" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10">20 layers · 32 heads</text>',
        '<text x="131" y="182" text-anchor="middle" class="mono" fill="var(--npc-accent-ink)" font-size="9.8">d_model = 2,048</text>',
        # Token strip echoed from Fig 3
        '<rect x="40" y="210" width="46" height="44" rx="6" fill="var(--npc-accent)" stroke="var(--npc-accent-ink)" stroke-width="1.2"/>',
        '<text x="63" y="232" text-anchor="middle" class="mono" fill="#FFFFFF" font-size="10.8" font-weight="600">[CLS]</text>',
        '<text x="63" y="246" text-anchor="middle" class="mono" fill="#FFFFFF" font-size="9.2">query</text>',
        '<rect x="94" y="210" width="132" height="44" rx="6" fill="var(--npc-svg-card)" stroke="var(--npc-line)" stroke-width="1"/>',
    ]
    for pi in range(5):
        px = 101 + pi * 24
        parts.append(
            f'<rect x="{px}" y="217" width="19" height="19" rx="3" fill="var(--npc-surface-2)" stroke="var(--npc-muted)" stroke-width="0.9"/>'
        )
    parts.extend([
        '<text x="160" y="248" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="9.8">p₁ · p₂ ··· p₁₅₃₆</text>',
        '<text x="133" y="286" text-anchor="middle" fill="var(--npc-ink)" font-size="11.5" font-weight="600">1 · Read attention row</text>',
        '<text x="133" y="304" text-anchor="middle" fill="var(--npc-muted)" font-size="10.8">Saved at inference for</text>',
        '<text x="133" y="320" text-anchor="middle" fill="var(--npc-muted)" font-size="10.8">every Transformer layer</text>',
        # Arrow 1 -> 2
        '<line x1="244" y1="196" x2="268" y2="196" stroke="var(--npc-accent-ink)" stroke-width="1.7" marker-end="url(#doc-f4-arr-acc)"/>',
        # =========================================================================
        # Stage 2: [CLS] -> Patch Attention Fan + 1D Colour-Coded Weight Bar Strip
        # =========================================================================
        '<rect x="271" y="54" width="244" height="284" rx="10" fill="var(--npc-svg-card)" stroke="var(--npc-line)" stroke-width="1.25"/>',
        '<text x="393" y="80" text-anchor="middle" fill="var(--npc-ink)" font-size="12.5" font-weight="600">2 · [CLS] → Patch weights</text>',
        '<text x="393" y="96" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10">Mean over 32 heads · 1 × 1,536</text>',
        # Visual fan area
        '<rect x="287" y="108" width="212" height="164" rx="8" fill="#0E1219" stroke="var(--npc-line)" stroke-width="1"/>',
    ])

    # [CLS] source node in fan
    cls_x, cls_y = 393, 134
    # 12 representative patch bars along the bottom of the fan
    bar_heights = [12, 16, 10, 22, 46, 68, 76, 52, 24, 14, 18, 11]
    bar_colors = [
        "#334155", "#3B82F6", "#334155", "#06B6D4",
        "#EAB308", "#F97316", "#EF4444", "#F97316",
        "#22C55E", "#334155", "#3B82F6", "#334155",
    ]
    bar_stroke_w = [0.9, 1.0, 0.8, 1.2, 2.0, 2.6, 3.0, 2.2, 1.2, 0.9, 1.0, 0.8]
    bar_op = [0.42, 0.5, 0.38, 0.62, 0.84, 0.92, 0.96, 0.86, 0.62, 0.42, 0.5, 0.38]

    for i, (bh, col, sw, op) in enumerate(zip(bar_heights, bar_colors, bar_stroke_w, bar_op)):
        bx = 299 + i * 16
        bcx = bx + 6
        bar_top = 258 - bh
        parts.append(
            f'<line x1="{cls_x}" y1="{cls_y + 13}" x2="{bcx}" y2="{bar_top - 2}" '
            f'stroke="{col}" stroke-width="{sw}" stroke-opacity="{op:.2f}"/>'
        )
        parts.append(
            f'<rect x="{bx}" y="{bar_top}" width="12" height="{bh}" rx="2" fill="{col}" fill-opacity="0.92"/>'
        )
    parts.extend([
        f'<rect x="{cls_x - 28}" y="{cls_y - 12}" width="56" height="26" rx="6" fill="var(--npc-accent)" stroke="#FFFFFF" stroke-width="1"/>',
        f'<text x="{cls_x}" y="{cls_y + 5}" text-anchor="middle" class="mono" fill="#FFFFFF" font-size="10.8" font-weight="600">[CLS]</text>',
        '<text x="393" y="294" text-anchor="middle" fill="var(--npc-muted)" font-size="10.8">Bright warm rays = patches</text>',
        '<text x="393" y="310" text-anchor="middle" fill="var(--npc-muted)" font-size="10.8">carrying strongest evidence</text>',
        '<text x="393" y="326" text-anchor="middle" class="mono" fill="var(--npc-accent-ink)" font-size="10">20 × 1,536 saved</text>',
        # Arrow 2 -> 3
        '<line x1="517" y1="196" x2="541" y2="196" stroke="var(--npc-muted)" stroke-width="1.7" marker-end="url(#doc-f4-arr)"/>',
        # =========================================================================
        # Stage 3: 3D Spatial Folding (8x8x24 stacked axial slice cards)
        # =========================================================================
        '<rect x="544" y="54" width="252" height="284" rx="10" fill="var(--npc-svg-card)" stroke="var(--npc-line)" stroke-width="1.25"/>',
        '<text x="670" y="80" text-anchor="middle" fill="var(--npc-ink)" font-size="12.5" font-weight="600">3 · Fold into 3D patch grid</text>',
        '<text x="670" y="96" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10">20 × 8 × 8 × 24 slices</text>',
        # Subtle back container
        '<rect x="560" y="108" width="220" height="164" rx="8" fill="var(--npc-svg-card-alt)" stroke="var(--npc-line)" stroke-width="1"/>',
        # Stacked 8x8 heatmap slices (back to front)
        _mini_slice_heatmap(574, 114, 98, hot_intensity=0.45, shift_y=-0.3),
        _mini_slice_heatmap(614, 126, 102, hot_intensity=0.72, shift_y=-0.1),
        _mini_slice_heatmap(654, 138, 106, hot_intensity=1.0, shift_y=0.0),
        '<text x="582" y="227" class="mono" fill="var(--npc-muted)" font-size="9.6">z=1</text>',
        '<text x="624" y="243" class="mono" fill="var(--npc-muted)" font-size="9.6">z=11</text>',
        '<text x="734" y="260" class="mono" fill="var(--npc-cyan)" font-size="9.8" font-weight="600">z=24</text>',
        '<text x="670" y="294" text-anchor="middle" fill="var(--npc-muted)" font-size="10.8">Restores each token to its</text>',
        '<text x="670" y="310" text-anchor="middle" fill="var(--npc-muted)" font-size="10.8">exact axial slice &amp; patch</text>',
        '<text x="670" y="326" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="10">8 × 8 patches / slice</text>',
        # Arrow 3 -> 4 (Layer reduction badge above arrow)
        '<line x1="798" y1="196" x2="822" y2="196" stroke="var(--npc-cyan)" stroke-width="1.7" marker-end="url(#doc-f4-arr-cyan)"/>',
        # =========================================================================
        # Stage 4: Layer Reduction & Smooth Axial MRI Overlay + LUT colourbar
        # =========================================================================
        '<rect x="825" y="54" width="271" height="284" rx="10" fill="var(--npc-svg-cyan-soft)" stroke="var(--npc-cyan)" stroke-width="1.4"/>',
        '<text x="960" y="80" text-anchor="middle" fill="var(--npc-ink)" font-size="12.5" font-weight="600">4 · Reduce &amp; overlay on MRI</text>',
        '<text x="960" y="96" text-anchor="middle" class="mono" fill="var(--npc-cyan)" font-size="10" font-weight="600">Mean / Max / Layer k · 320×320</text>',
        # Matte dark PACS axial viewport
        '<rect x="849" y="108" width="222" height="164" rx="8" fill="#0B0D11" stroke="var(--npc-line)" stroke-width="1.1"/>',
        # Axial head & skull base silhouette
        '<ellipse cx="960" cy="190" rx="76" ry="62" fill="#1E2532" stroke="#475569" stroke-width="1.5"/>',
        '<ellipse cx="960" cy="190" rx="64" ry="51" fill="#141923"/>',
        # Posterior spine / clivus landmarks
        '<ellipse cx="960" cy="236" rx="22" ry="9" fill="#2A3346"/>',
        '<ellipse cx="960" cy="158" rx="24" ry="11" fill="#273042"/>',
        # Nasopharynx airway cavity
        '<path d="M 926 184 Q 960 166 994 184 L 986 208 Q 960 198 934 208 z" fill="#07090E" stroke="#334155" stroke-width="1"/>',
        # Dashed midline
        '<line x1="960" y1="116" x2="960" y2="250" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="4 4" opacity="0.65"/>',
        # Smooth heatmap glow
        '<ellipse cx="977" cy="191" rx="56" ry="44" fill="url(#doc-f4-hot)"/>',
        # Cyan tumour contour
        '<path d="M 956 176 C 966 168, 992 174, 998 189 C 1002 203, 986 211, 968 206 C 954 202, 948 187, 956 176 z" '
        'fill="none" stroke="#00E5FF" stroke-width="2"/>',
        # Orientation chips
        '<rect x="857" y="116" width="18" height="18" rx="3" fill="#111827" fill-opacity="0.85"/>',
        '<text x="866" y="129" text-anchor="middle" class="mono" fill="#FBBF24" font-size="10.5" font-weight="600">R</text>',
        '<rect x="1045" y="116" width="18" height="18" rx="3" fill="#111827" fill-opacity="0.85"/>',
        '<text x="1054" y="129" text-anchor="middle" class="mono" fill="#38BDF8" font-size="10.5" font-weight="600">L</text>',
        # Compact Turbo colourbar inside viewport
        '<rect x="865" y="254" width="190" height="8" rx="3" fill="url(#doc-f4-turbo)" stroke="#334155" stroke-width="0.6"/>',
        '<text x="960" y="294" text-anchor="middle" fill="var(--npc-ink)" font-size="10.8" font-weight="500">Smooth upsampling + cyan mask</text>',
        '<text x="960" y="310" text-anchor="middle" fill="var(--npc-muted)" font-size="10.5">Case-wide min-max [0–255]</text>',
        '<text x="960" y="326" text-anchor="middle" class="mono" fill="var(--npc-cyan)" font-size="10" font-weight="600">Turbo · Inferno · JET</text>',
        # Bottom legend strip
        '<rect x="24" y="356" width="1072" height="44" rx="8" fill="var(--npc-svg-card)" stroke="var(--npc-line)" stroke-width="1"/>',
        '<text x="42" y="382" fill="var(--npc-ink)" font-size="11.5" font-weight="600">Viewer LUTs:</text>',
        '<rect x="128" y="372" width="96" height="12" rx="3" fill="url(#doc-f4-turbo)" stroke="var(--npc-line)" stroke-width="0.7"/>',
        '<text x="232" y="382" class="mono" fill="var(--npc-muted)" font-size="10.4">Turbo (default)</text>',
        '<rect x="348" y="372" width="96" height="12" rx="3" fill="url(#doc-f4-inferno)" stroke="var(--npc-line)" stroke-width="0.7"/>',
        '<text x="452" y="382" class="mono" fill="var(--npc-muted)" font-size="10.4">Inferno</text>',
        '<rect x="520" y="372" width="96" height="12" rx="3" fill="url(#doc-f4-jet)" stroke="var(--npc-line)" stroke-width="0.7"/>',
        '<text x="624" y="382" class="mono" fill="var(--npc-muted)" font-size="10.4">JET</text>',
        '<line x1="664" y1="366" x2="664" y2="390" stroke="var(--npc-line)" stroke-width="1"/>',
        '<text x="682" y="382" fill="var(--npc-muted)" font-size="10.8">Relative focus within this case — never absolute malignancy risk.</text>',
    ])

    return _svg_wrap(
        "".join(parts),
        width=1120,
        height=416,
        aria_label=(
            "Four-stage visual explanation of how the self-attention map is built: "
            "starting directly from Fig 3's 20-layer Transformer block with a single CLS token, "
            "extracting CLS-to-patch attention rays and a colour-coded weight bar strip, "
            "folding weights back into stacked 8 by 8 by 24 axial heatmap slices, "
            "and reducing layers via mean, max, or single layer onto a smooth 320 by 320 axial MRI "
            "overlay with cyan tumour contour and Turbo, Inferno, or JET LUT."
        ),
    )


def build_lr_mirror_svg() -> str:
    """Figure 5: L<->R mirror merge workflow + real de-identified asymmetrical NPC case."""
    ori_uri = _load_doc_asset_data_uri("lr_asym_ori.png")
    mir_uri = _load_doc_asset_data_uri("lr_asym_mir.png")
    mrg_uri = _load_doc_asset_data_uri("lr_asym_merged.png")

    defs = (
        "<defs>"
        + _arrow_marker_def("doc-f5-arr", "var(--npc-muted)")
        + _arrow_marker_def("doc-f5-arr-acc", "var(--npc-accent-ink)")
        + _arrow_marker_def("doc-f5-arr-cyan", "var(--npc-cyan)")
        + '<clipPath id="doc-f5-clip-ori"><rect x="64" y="330" width="248" height="223" rx="6"/></clipPath>'
        + '<clipPath id="doc-f5-clip-mir"><rect x="436" y="330" width="248" height="223" rx="6"/></clipPath>'
        + '<clipPath id="doc-f5-clip-mrg"><rect x="808" y="330" width="248" height="223" rx="6"/></clipPath>'
        + "</defs>"
    )

    parts = [
        defs,
        '<rect x="0" y="0" width="1120" height="638" rx="8" fill="var(--npc-bg)" fill-opacity="0.35"/>',
        # =========================================================================
        # TOP BAND: How L<->R Mirror Merge works (Symmetric TTA)
        # =========================================================================
        '<text x="24" y="32" fill="var(--npc-ink)" font-size="15" font-weight="600">Optional L↔R mirror merge (symmetric test-time augmentation)</text>',
        '<text x="1096" y="32" text-anchor="end" class="mono" fill="var(--npc-muted)" font-size="11">~2× discriminator time · zero extra VRAM</text>',
        '<rect x="24" y="48" width="1072" height="202" rx="10" fill="var(--npc-svg-card)" stroke="var(--npc-line)" stroke-width="1.25"/>',
        # Shared input pill
        '<rect x="44" y="122" width="128" height="54" rx="8" fill="var(--npc-svg-card-alt)" stroke="var(--npc-line)" stroke-width="1.2"/>',
        '<text x="108" y="146" text-anchor="middle" fill="var(--npc-ink)" font-size="12" font-weight="600">ROI volume</text>',
        '<text x="108" y="163" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10">320 × 320 × 25</text>',
        # Fork lines
        '<path d="M 172 149 H 192 V 96 H 212" fill="none" stroke="var(--npc-muted)" stroke-width="1.4" marker-end="url(#doc-f5-arr)"/>',
        '<path d="M 172 149 H 192 V 202 H 212" fill="none" stroke="var(--npc-accent-ink)" stroke-width="1.4" marker-end="url(#doc-f5-arr-acc)"/>',
        # Top branch: Original
        '<rect x="216" y="72" width="150" height="48" rx="7" fill="var(--npc-svg-card-alt)" stroke="var(--npc-line)" stroke-width="1.1"/>',
        '<text x="291" y="93" text-anchor="middle" fill="var(--npc-ink)" font-size="11.5" font-weight="600">Original orientation</text>',
        '<text x="291" y="109" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10">Unflipped ROI</text>',
        '<line x1="368" y1="96" x2="394" y2="96" stroke="var(--npc-muted)" stroke-width="1.4" marker-end="url(#doc-f5-arr)"/>',
        '<rect x="398" y="72" width="136" height="48" rx="7" fill="var(--npc-svg-accent-soft)" stroke="var(--npc-accent-ink)" stroke-width="1.2"/>',
        '<text x="466" y="93" text-anchor="middle" fill="var(--npc-ink)" font-size="11.5" font-weight="600">rAIdiologist</text>',
        '<text x="466" y="109" text-anchor="middle" class="mono" fill="var(--npc-accent-ink)" font-size="10">Pass 1</text>',
        '<line x1="536" y1="96" x2="562" y2="96" stroke="var(--npc-muted)" stroke-width="1.4" marker-end="url(#doc-f5-arr)"/>',
        '<rect x="566" y="72" width="212" height="48" rx="7" fill="var(--npc-svg-card-alt)" stroke="var(--npc-line)" stroke-width="1.1"/>',
        '<text x="672" y="93" text-anchor="middle" fill="var(--npc-ink)" font-size="11.5" font-weight="600">Original heatmap &amp; logit</text>',
        '<text x="672" y="109" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10">H_orig · z_orig</text>',
        # Bottom branch: L<->R Flip + Flip back
        '<rect x="216" y="178" width="150" height="48" rx="7" fill="var(--npc-svg-accent-soft)" stroke="var(--npc-accent-ink)" stroke-width="1.2"/>',
        '<text x="291" y="199" text-anchor="middle" fill="var(--npc-ink)" font-size="11.5" font-weight="600">Horizontal L↔R flip</text>',
        '<text x="291" y="215" text-anchor="middle" class="mono" fill="var(--npc-accent-ink)" font-size="10">Mirrored anatomy</text>',
        '<line x1="368" y1="202" x2="394" y2="202" stroke="var(--npc-accent-ink)" stroke-width="1.4" marker-end="url(#doc-f5-arr-acc)"/>',
        '<rect x="398" y="178" width="136" height="48" rx="7" fill="var(--npc-svg-accent-soft)" stroke="var(--npc-accent-ink)" stroke-width="1.2"/>',
        '<text x="466" y="199" text-anchor="middle" fill="var(--npc-ink)" font-size="11.5" font-weight="600">rAIdiologist</text>',
        '<text x="466" y="215" text-anchor="middle" class="mono" fill="var(--npc-accent-ink)" font-size="10">Pass 2</text>',
        '<line x1="536" y1="202" x2="562" y2="202" stroke="var(--npc-cyan)" stroke-width="1.5" marker-end="url(#doc-f5-arr-cyan)"/>',
        '<rect x="566" y="178" width="212" height="48" rx="7" fill="var(--npc-svg-cyan-soft)" stroke="var(--npc-cyan)" stroke-width="1.4"/>',
        '<text x="672" y="199" text-anchor="middle" fill="var(--npc-ink)" font-size="11.3" font-weight="600">Flip heatmap back to anatomy</text>',
        '<text x="672" y="215" text-anchor="middle" class="mono" fill="var(--npc-cyan)" font-size="10" font-weight="600">H_flip_aligned · z_flip</text>',
        # Merge bracket into 50/50 Merge
        '<path d="M 778 96 H 804 V 202 H 778" fill="none" stroke="var(--npc-cyan)" stroke-width="1.5"/>',
        '<line x1="804" y1="149" x2="834" y2="149" stroke="var(--npc-cyan)" stroke-width="1.6" marker-end="url(#doc-f5-arr-cyan)"/>',
        # 50/50 Merge box
        '<rect x="838" y="88" width="236" height="122" rx="9" fill="var(--npc-svg-neg-soft)" stroke="var(--npc-neg)" stroke-width="1.4"/>',
        '<text x="956" y="114" text-anchor="middle" fill="var(--npc-ink)" font-size="13.5" font-weight="600">50 / 50 Merge</text>',
        '<line x1="858" y1="126" x2="1054" y2="126" stroke="var(--npc-line)" stroke-width="1"/>',
        '<text x="956" y="146" text-anchor="middle" fill="var(--npc-ink)" font-size="10.8" font-weight="600">Aligned heatmap</text>',
        '<text x="956" y="162" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10.2">½ (H_orig + H_flip_aligned)</text>',
        '<text x="956" y="182" text-anchor="middle" fill="var(--npc-ink)" font-size="10.8" font-weight="600">Averaged score</text>',
        '<text x="956" y="198" text-anchor="middle" class="mono" fill="var(--npc-neg)" font-size="10.2" font-weight="600">z̄ = ½ (z_orig + z_flip) → σ(z̄)</text>',
        # =========================================================================
        # BOTTOM BAND: Real De-Identified Asymmetrical NPC Case Showcase
        # =========================================================================
        '<text x="24" y="280" fill="var(--npc-ink)" font-size="14" font-weight="600">Illustrative asymmetrical NPC case</text>',
        '<text x="1096" y="280" text-anchor="end" class="mono" fill="var(--npc-muted)" font-size="10.8">Left-dominant mass · cyan = tumour mask · dashed = midline</text>',
        # Card 1: Original pass only
        '<rect x="24" y="294" width="328" height="328" rx="10" fill="var(--npc-svg-card)" stroke="var(--npc-line)" stroke-width="1.25"/>',
        '<text x="44" y="317" fill="var(--npc-ink)" font-size="12.5" font-weight="600">1 · Original pass only</text>',
        '<text x="332" y="317" text-anchor="end" class="mono" fill="var(--npc-warn)" font-size="10.2" font-weight="600">Laterality bias</text>',
        '<rect x="64" y="330" width="248" height="223" rx="6" fill="#0B0D11" stroke="var(--npc-line)" stroke-width="1.1"/>',
        f'<image href="{ori_uri}" x="64" y="330" width="248" height="223" preserveAspectRatio="xMidYMid slice" clip-path="url(#doc-f5-clip-ori)"/>',
        '<rect x="64" y="330" width="248" height="223" rx="6" fill="none" stroke="var(--npc-line)" stroke-width="1.1"/>',
        '<text x="188" y="576" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="10.8" font-weight="600">Dice@0.40 = 0.026 · Centre err 7.8 mm</text>',
        '<text x="188" y="596" text-anchor="middle" fill="var(--npc-muted)" font-size="10.5">Faint activation despite large left-dominant mass</text>',
        '<text x="188" y="611" text-anchor="middle" fill="var(--npc-muted)" font-size="10.5">sitting across the nasopharyngeal midline.</text>',
        # Plus connector 1 -> 2
        '<circle cx="374" cy="442" r="14" fill="var(--npc-surface-2)" stroke="var(--npc-line)" stroke-width="1.2"/>',
        '<text x="374" y="447" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="15" font-weight="600">+</text>',
        # Card 2: Mirrored (aligned back)
        '<rect x="396" y="294" width="328" height="328" rx="10" fill="var(--npc-svg-card)" stroke="var(--npc-cyan)" stroke-width="1.3"/>',
        '<text x="416" y="317" fill="var(--npc-ink)" font-size="12.5" font-weight="600">2 · L↔R Mirrored (aligned back)</text>',
        '<text x="704" y="317" text-anchor="end" class="mono" fill="var(--npc-cyan)" font-size="10.2" font-weight="600">Flipped back</text>',
        '<rect x="436" y="330" width="248" height="223" rx="6" fill="#0B0D11" stroke="var(--npc-cyan)" stroke-width="1.1"/>',
        f'<image href="{mir_uri}" x="436" y="330" width="248" height="223" preserveAspectRatio="xMidYMid slice" clip-path="url(#doc-f5-clip-mir)"/>',
        '<rect x="436" y="330" width="248" height="223" rx="6" fill="none" stroke="var(--npc-cyan)" stroke-width="1.1"/>',
        '<text x="560" y="576" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="10.8" font-weight="600">Dice@0.40 = 0.235</text>',
        '<text x="560" y="596" text-anchor="middle" fill="var(--npc-muted)" font-size="10.5">Flipping moves the lesion to the opposite side,</text>',
        '<text x="560" y="611" text-anchor="middle" fill="var(--npc-muted)" font-size="10.5">recovering strong focus inside the cyan mask.</text>',
        # Arrow connector 2 -> 3
        '<circle cx="746" cy="442" r="14" fill="var(--npc-svg-neg-soft)" stroke="var(--npc-neg)" stroke-width="1.2"/>',
        '<text x="746" y="447" text-anchor="middle" class="mono" fill="var(--npc-neg)" font-size="14" font-weight="600">→</text>',
        # Card 3: Merged L<->R Average
        '<rect x="768" y="294" width="328" height="328" rx="10" fill="var(--npc-svg-card)" stroke="var(--npc-neg)" stroke-width="1.5"/>',
        '<text x="788" y="317" fill="var(--npc-ink)" font-size="12.5" font-weight="600">3 · Merged L↔R Average</text>',
        '<text x="1076" y="317" text-anchor="end" class="mono" fill="var(--npc-neg)" font-size="10.2" font-weight="600">10× overlap</text>',
        '<rect x="808" y="330" width="248" height="223" rx="6" fill="#0B0D11" stroke="var(--npc-neg)" stroke-width="1.2"/>',
        f'<image href="{mrg_uri}" x="808" y="330" width="248" height="223" preserveAspectRatio="xMidYMid slice" clip-path="url(#doc-f5-clip-mrg)"/>',
        '<rect x="808" y="330" width="248" height="223" rx="6" fill="none" stroke="var(--npc-neg)" stroke-width="1.2"/>',
        '<text x="932" y="576" text-anchor="middle" class="mono" fill="var(--npc-neg)" font-size="10.6" font-weight="600">Dice@0.40 = 0.272 · Centre err 3.4 mm</text>',
        '<text x="932" y="596" text-anchor="middle" fill="var(--npc-muted)" font-size="10.5">Hotspot locked strictly onto the diseased side</text>',
        '<text x="932" y="611" text-anchor="middle" fill="var(--npc-muted)" font-size="10.5">without smearing into healthy tissue.</text>',
    ]

    return _svg_wrap(
        "".join(parts),
        width=1120,
        height=638,
        aria_label=(
            "Top band shows optional L-R mirror merge symmetric test-time augmentation: running rAIdiologist on "
            "both the original ROI and horizontally flipped ROI, flipping the mirrored heatmap back to true anatomy, "
            "and averaging both heatmaps and logits 50-50. Bottom band displays three de-identified MRI overlays "
            "from an illustrative asymmetrical left-dominant NPC case comparing Original pass only (Dice@0.40 0.026, "
            "centre error 7.8 mm), L-R Mirrored aligned back (Dice@0.40 0.235), and Merged L-R Average "
            "(Dice@0.40 0.272, 10x overlap, centre error 3.4 mm)."
        ),
    )


def render_docs_page(*, on_back: Callable[[], None], has_outcomes: bool = False, theme: str = "dark") -> None:
    """Render the illustrated Documentation ('How it works') page."""
    st.markdown(DOCS_CSS + (DOCS_LIGHT_VARS if theme == "light" else ""), unsafe_allow_html=True)

    top_l, top_r = st.columns([2, 3], vertical_alignment="center")
    with top_l:
        st.button(
            "Back to screening",
            icon=":material/arrow_back:",
            on_click=on_back,
            key="docs_back_top_btn",
            help="Return to the screening workspace without losing loaded results.",
        )
    with top_r:
        if has_outcomes:
            st.markdown(
                '<div style="display:flex;justify-content:flex-end;">'
                '<span class="npc-docs-top-status">'
                '<span class="npc-docs-status-dot"></span>'
                'Active case results preserved'
                '</span></div>',
                unsafe_allow_html=True,
            )

    hero_html = _compact_html(
        '<div class="npc-docs-hero">'
        '<div class="npc-docs-kicker">Architecture &amp; clinical interpretation guide</div>'
        '<div class="npc-docs-title" role="heading" aria-level="2">How the NPC Detection Pipeline works</div>'
        '<p class="npc-docs-lead">'
        'A visual walkthrough of every stage from raw T2-weighted fat-suppressed MRI to tumour localisation, '
        'Transformer malignancy scoring, self-attention visualisation, and optional L↔R mirror merge. '
        'All figures render offline using your active display theme.'
        '</p>'
        '<div class="npc-docs-nav">'
        '<a href="#sec-overview"><span class="npc-docs-nav-num">01</span>Pipeline overview</a>'
        '<a href="#sec-prep"><span class="npc-docs-nav-num">02</span>Normalise &amp; localise</a>'
        '<a href="#sec-decision"><span class="npc-docs-nav-num">03</span>Screening decision</a>'
        '<a href="#sec-attention"><span class="npc-docs-nav-num">04</span>Self-attention maps</a>'
        '<a href="#sec-enhancement"><span class="npc-docs-nav-num">05</span>L↔R Mirror Merge</a>'
        '</div>'
        '</div>'
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    # Section 1: End-to-end overview
    st.markdown(
        _compact_html(
            '<div id="sec-overview" class="npc-docs-section npc-docs-section-first">'
            '<div class="npc-docs-sec-head">'
            '<span class="npc-docs-sec-num">01</span>'
            '<div class="npc-docs-sec-title">End-to-end pipeline overview</div>'
            '</div>'
            '<p class="npc-docs-body">'
            'Whether cases arrive as local NIfTI files, DICOM folders/archives, or a PACS query, '
            'the pipeline automatically identifies the best axial pre-contrast <strong>T2w-fs</strong> series '
            '(extracting the water contrast when given a multi-contrast DIXON stack), standardises intensity and '
            'voxel spacing, isolates a tumour-centred ROI, and scores malignancy with inspectable self-attention maps.'
            '</p>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        _figure_card(
            build_pipeline_overview_svg(),
            "Fig 1",
            "Complete flow from MRI input and DICOM tag-based series ranking through PACS viewer review and export.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        _compact_html(
            '<div class="npc-docs-grid-3">'
            '<div class="npc-docs-card">'
            '<div class="npc-docs-card-title">DIXON &amp; DICOM tag ranking</div>'
            '<p class="npc-docs-card-text">Scores series by modality, T2w weighting, fat suppression, axial orientation, '
            'and slice spacing while hiding single-instance scouts, coronal/sagittal planes, and post-contrast scans by default.</p>'
            '</div>'
            '<div class="npc-docs-card">'
            '<div class="npc-docs-card-title">Content-addressable caching</div>'
            '<p class="npc-docs-card-text">Preprocessing and inference keys hash the actual voxel/DICOM bytes and model weights '
            'with SHA-256, so re-running the same study reuses cached work even under a new filename.</p>'
            '</div>'
            '<div class="npc-docs-card">'
            '<div class="npc-docs-card-title">Offline clinical privacy</div>'
            '<p class="npc-docs-card-text">Pulled PACS studies live in ephemeral session storage with PHI-redacted logs. '
            'The Canvas2D PACS viewer makes zero external network requests and keeps export opt-in.</p>'
            '</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )

    # Section 2: Preprocessing & Tumour Localisation
    st.markdown(
        _compact_html(
            '<div id="sec-prep" class="npc-docs-section">'
            '<div class="npc-docs-sec-head">'
            '<span class="npc-docs-sec-num">02</span>'
            '<div class="npc-docs-sec-title">Preprocessing &amp; tumour localisation</div>'
            '</div>'
            '<p class="npc-docs-body">'
            'Scanner vendors produce widely varying T2w-fs intensity scales and slice geometries. '
            '<strong>Nyul intensity normalisation</strong> aligns every case to a shared piecewise-linear landmark scale '
            'before resampling into canonical RAS+ space at <code>0.45 × 0.45 × 4.0 mm</code>. '
            'A 3-stage <code>UNetLocTexHistDeeper</code> segmenter then refines the nasopharyngeal tumour contour '
            'to centre the <code>320 × 320 × 25</code> discrimination crop.'
            '</p>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        _figure_card(
            build_preprocess_localise_svg(),
            "Fig 2",
            "Left: Nyul histogram alignment, RAS+ voxel resampling, and Huang tissue mask. "
            "Right: Coarse, grow/dilate, and fine localisation producing the tumour-centred 320×320×25 crop.",
        ),
        unsafe_allow_html=True,
    )

    # Section 3: How the Screening Decision Is Derived (Core path only)
    st.markdown(
        _compact_html(
            '<div id="sec-decision" class="npc-docs-section">'
            '<div class="npc-docs-sec-head">'
            '<span class="npc-docs-sec-num">03</span>'
            '<div class="npc-docs-sec-title">How the screening decision is derived</div>'
            '</div>'
            '<p class="npc-docs-body">'
            'The discrimination network (<strong>rAIdiologist</strong>) encodes each of the 24 active axial slices '
            'with <code>SWRAN_Block</code> (5 stride-2 pools plus slice-wise attention) and pools each slice into an '
            '<code>8 × 8</code> grid of 2,048-dimensional vectors, yielding <strong>1,536 spatial patch tokens</strong>. '
            'A <strong>single <code>[CLS]</code> query token</strong> is prepended to form <strong>1,537 tokens</strong>, '
            'passes through a <strong>20-layer Transformer Encoder</strong> (<code>d_model = 2048</code>, 32 heads), '
            'and is read out via LayerNorm, a linear projection, and sigmoid to produce the malignancy probability '
            'compared against the <strong>50% decision threshold</strong>.'
            '</p>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        _figure_card(
            build_discrimination_decision_svg(),
            "Fig 3",
            "Core rAIdiologist scoring path using a single [CLS] query token (1 + 1,536 tokens) and a 50% decision threshold.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        _compact_html(
            '<div class="npc-docs-card">'
            '<div class="npc-docs-card-title">Threshold &amp; borderline caution band</div>'
            '<p class="npc-docs-card-text">Scores at or above <strong>50%</strong> are labelled <strong>Suspicious</strong>; '
            'scores below <strong>50%</strong> are labelled <strong>Not suspicious</strong>. Cases falling between '
            '<strong>40% and 60%</strong> display a borderline caution badge to prompt closer radiologist review.</p>'
            '</div>'
            '<p class="npc-docs-xref">For symmetric scoring and improved heatmap consistency on asymmetrical tumours, '
            'see the optional <a href="#sec-enhancement">L↔R Mirror Merge (Section 05)</a>.</p>'
        ),
        unsafe_allow_html=True,
    )

    # Section 4: How the Self-Attention Map Is Built (Rich visual flow, no dense option specs)
    st.markdown(
        _compact_html(
            '<div id="sec-attention" class="npc-docs-section">'
            '<div class="npc-docs-sec-head">'
            '<span class="npc-docs-sec-num">04</span>'
            '<div class="npc-docs-sec-title">How the self-attention map is built</div>'
            '</div>'
            '<p class="npc-docs-body">'
            'Each of the 20 Transformer layers in Fig 3 records how strongly the single <strong><code>[CLS]</code> '
            'query token</strong> attends to every spatial patch token across all 24 slices (averaged over 32 heads). '
            'Folding those 1D weights back into 3D axial patch space and smoothly upsampling onto the MRI highlights '
            'the exact anatomy that informed the screening score.'
            '</p>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        _figure_card(
            build_attention_pipeline_svg(),
            "Fig 4",
            "Visual extraction of [CLS]→Patch attention weights directly from Fig 3's Transformer block, "
            "3D folding across axial slices, layer reduction (Mean / Max / Layer k), and smooth MRI overlay.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        _compact_html(
            '<div class="npc-docs-callout">'
            '<div>'
            '<div class="npc-docs-callout-title">Reading attention maps safely</div>'
            '<p class="npc-docs-callout-text">'
            'Self-attention colours are scaled <strong>min-max per case</strong> to <code>[0, 255]</code> and never '
            'depend on the malignancy probability: a bright hotspot in a low-score scan shows where the model looked '
            'most closely inside that case, not absolute tumour risk. Optional <strong>Enhanced D1</strong> refines '
            'midline coverage while keeping the score unchanged; toggle <strong>Show attention resolution grid</strong> '
            'inside the viewer&rsquo;s <em>Attention Display Option</em> drawer to inspect the underlying patch grid.'
            '</p>'
            '</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )

    # Section 5: Performance Enhancement Option — L<->R Mirror Merge
    st.markdown(
        _compact_html(
            '<div id="sec-enhancement" class="npc-docs-section">'
            '<div class="npc-docs-sec-head">'
            '<span class="npc-docs-sec-num">05</span>'
            '<div class="npc-docs-sec-title">Performance enhancement option: L↔R mirror merge</div>'
            '</div>'
            '<p class="npc-docs-body">'
            'Nasopharyngeal carcinoma often presents asymmetrically across the midline. When enabled in the '
            '<strong>Advanced</strong> expander, <strong>L↔R mirror merge</strong> runs the model on both the original '
            'ROI and its horizontal left-right mirror, flips the mirrored heatmap back into true patient anatomy, '
            'and averages both heatmaps and logits 50/50. In asymmetrical cases where a single pass under-activates '
            'on the lesion, mirroring recovers strong, well-centred attention on the diseased side.'
            '</p>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        _figure_card(
            build_lr_mirror_svg(),
            "Fig 5",
            "Top: Two-pass L↔R mirror merge workflow with flip-back alignment before 50/50 averaging. "
            "Bottom: De-identified asymmetrical NPC case showing improved lesion overlap (Dice@0.40: 0.026 → 0.272) "
            "and localisation accuracy (centre error: 7.8 mm → 3.4 mm) without smearing onto healthy contralateral tissue.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        _compact_html(
            '<div class="npc-docs-grid-2">'
            '<div class="npc-docs-card">'
            '<div class="npc-docs-card-title">More reliable heatmaps &amp; scores</div>'
            '<p class="npc-docs-card-text">Averaging original and mirrored passes cancels unilateral laterality bias '
            'and suppresses spurious peaks along airway margins, producing steadier malignancy probabilities and '
            'more dependable visual localisation across left- and right-sided tumours.</p>'
            '</div>'
            '<div class="npc-docs-card">'
            '<div class="npc-docs-card-title">Preserves true tumour asymmetry</div>'
            '<p class="npc-docs-card-text">Because the mirrored heatmap is <strong>flipped back to true anatomy</strong> '
            'before 50/50 averaging, focal unilateral lesions stay locked on the diseased side rather than blurring '
            'across the midline. Runs sequentially in <strong>~2× discriminator time</strong> with zero extra VRAM.</p>'
            '</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )

    st.button(
        "Back to screening",
        icon=":material/arrow_back:",
        on_click=on_back,
        key="docs_back_bottom_btn",
        help="Return to the screening workspace without losing loaded results.",
    )


def get_all_svg_builders() -> tuple[Callable[[], str], ...]:
    """Return all SVG builder functions (used by automated integrity tests)."""
    return (
        build_pipeline_overview_svg,
        build_preprocess_localise_svg,
        build_discrimination_decision_svg,
        build_attention_pipeline_svg,
        build_lr_mirror_svg,
    )


def strip_html_tags(text: str) -> str:
    """Helper for text auditing (removes tags while preserving visible labels)."""
    return re.sub(r"<[^>]+>", " ", text)
