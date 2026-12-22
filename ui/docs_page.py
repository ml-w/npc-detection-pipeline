"""Illustrated documentation page ("How it works") for the NPC Detection Pipeline.

All vector figures are emitted as offline inline SVG (zero external URLs) and
style themselves via the application's CSS custom properties so they stay crisp
and WCAG-legible across both Dark PACS and Light Daylight Clinic themes.
"""
from __future__ import annotations

import html
import re
from typing import Callable

import streamlit as st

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
[data-testid="stMarkdownContainer"] .npc-docs-body code,
.npc-docs-body code,
[data-testid="stMarkdownContainer"] .npc-docs-table code,
.npc-docs-table code {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.82rem;
  background: var(--npc-surface-2);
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
.npc-docs-table-wrap {
  border: 1px solid var(--npc-line);
  border-radius: 10px;
  background: var(--npc-surface);
  overflow-x: auto;
  margin: 12px 0 16px 0;
}
.npc-docs-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.84rem;
  font-variant-numeric: tabular-nums;
}
.npc-docs-table th,
.npc-docs-table td {
  text-align: left;
  padding: 10px 14px;
  border-top: none;
  border-left: none;
  border-right: none;
  border-bottom: 1px solid var(--npc-line);
  vertical-align: top;
}
.npc-docs-table tr:last-child td {
  border-bottom: none;
}
[data-testid="stMarkdownContainer"] .npc-docs-table th,
.npc-docs-table th {
  font-weight: 600 !important;
  font-size: 0.79rem !important;
  color: var(--npc-muted) !important;
  background: var(--npc-surface-2);
  white-space: nowrap;
}
[data-testid="stMarkdownContainer"] .npc-docs-table td,
.npc-docs-table td {
  color: var(--npc-ink) !important;
}
[data-testid="stMarkdownContainer"] .npc-docs-table td.muted,
.npc-docs-table td.muted {
  color: var(--npc-muted) !important;
}
.npc-docs-mono {
  font-family: 'IBM Plex Mono', monospace;
  font-variant-numeric: tabular-nums;
  font-size: 0.8rem;
}
.npc-docs-badge {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 6px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.76rem;
  font-weight: 500;
  border: 1px solid var(--npc-line);
  background: var(--npc-surface-2);
  white-space: nowrap;
}
[data-testid="stMarkdownContainer"] .npc-docs-badge.ok,
.npc-docs-badge.ok {
  color: var(--npc-neg) !important;
  background: var(--npc-neg-bg);
  border-color: transparent;
}
[data-testid="stMarkdownContainer"] .npc-docs-badge.warn,
.npc-docs-badge.warn {
  color: var(--npc-warn) !important;
  background: var(--npc-warn-bg);
  border-color: transparent;
}
[data-testid="stMarkdownContainer"] .npc-docs-badge.accent,
.npc-docs-badge.accent {
  color: var(--npc-accent-ink) !important;
  background: var(--npc-svg-accent-soft);
  border-color: transparent;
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
  margin: 18px 0 20px 0;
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
  .npc-docs-table {
    font-size: 0.78rem;
  }
  .npc-docs-table th,
  .npc-docs-table td {
    padding: 8px 10px;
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
        # Bottom output pill
        parts.append(
            f'<rect x="{x + 12}" y="{card_y + card_h - 32}" width="{card_w - 24}" height="22" rx="5" '
            f'fill="var(--npc-surface-2)" stroke="var(--npc-line)" stroke-width="0.9"/>'
        )
        parts.append(
            f'<text x="{x + card_w / 2:.1f}" y="{card_y + card_h - 17}" text-anchor="middle" '
            f'class="mono" fill="var(--npc-ink)" font-size="10.8" font-weight="500">{html.escape(foot)}</text>'
        )

        # Arrow to next card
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

    # Bottom shared infrastructure strip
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
        '<text x="44" y="70" fill="var(--npc-ink)" font-size="15" font-weight="600">Intensity & spatial normalisation</text>',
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
        '<text x="58" y="272" fill="var(--npc-ink)" font-size="12" font-weight="600">RAS+ canonical spatial resampling & tissue mask</text>',
        # Raw variable voxel schematic
        '<rect x="56" y="286" width="66" height="44" rx="4" fill="var(--npc-surface)" stroke="var(--npc-muted)" stroke-width="1.2" stroke-dasharray="4 3"/>',
        '<text x="89" y="305" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="9.8">Variable</text>',
        '<text x="89" y="320" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="9.6">spacing</text>',
        '<line x1="126" y1="308" x2="152" y2="308" stroke="var(--npc-muted)" stroke-width="1.4" marker-end="url(#doc-f2-arr)"/>',
        # Standardised voxel schematic
        '<rect x="156" y="286" width="132" height="44" rx="5" fill="var(--npc-svg-accent-soft)" stroke="var(--npc-accent-ink)" stroke-width="1.4"/>',
        '<text x="222" y="305" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="11" font-weight="600">0.45 × 0.45 × 4.0</text>',
        '<text x="222" y="320" text-anchor="middle" class="mono" fill="var(--npc-accent-ink)" font-size="10">mm · RAS+ grid</text>',
        # Tissue mask badge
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

    # Three axial schematic tiles for Coarse -> Grow/Dilate -> Fine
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
        # Axial head/nasopharynx schematic
        cx, cy = sx + 87, 178
        parts.append(
            f'<ellipse cx="{cx}" cy="{cy}" rx="58" ry="48" fill="var(--npc-svg-mri-bg)" stroke="var(--npc-svg-mri-hi)" stroke-width="1.4"/>'
        )
        # Subtle inner anatomy (airway + skull base + posterior wall)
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
            # Fine cyan contour
            parts.append(
                f'<path d="M {cx + 2} {cy - 4} C {cx + 8} {cy - 12}, {cx + 26} {cy - 9}, {cx + 28} {cy + 2} '
                f'C {cx + 30} {cy + 13}, {cx + 16} {cy + 16}, {cx + 6} {cy + 10} C {cx} {cy + 6}, {cx - 2} {cy + 1}, {cx + 2} {cy - 4} z" '
                f'fill="var(--npc-svg-cyan-soft)" fill-opacity="0.55" stroke="var(--npc-cyan)" stroke-width="2.2"/>'
            )
            # Crop crosshair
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

    # Output ROI Crop card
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
    """Figure 3: How the screening decision is derived (ONLY a single [CLS] query token)."""
    defs = (
        "<defs>"
        + _arrow_marker_def("doc-f3-arr", "var(--npc-muted)")
        + _arrow_marker_def("doc-f3-arr-acc", "var(--npc-accent-ink)")
        + _arrow_marker_def("doc-f3-arr-cyan", "var(--npc-cyan)")
        + "</defs>"
    )
    parts = [
        defs,
        '<rect x="0" y="0" width="1120" height="448" rx="8" fill="var(--npc-bg)" fill-opacity="0.35"/>',
        '<text x="24" y="32" fill="var(--npc-ink)" font-size="15" font-weight="600">rAIdiologist discrimination forward pass</text>',
        '<text x="1096" y="32" text-anchor="end" class="mono" fill="var(--npc-accent-ink)" font-size="11.2">1 [CLS] + 1,536 patch tokens = 1,537 total</text>',
        # Box 1: ROI Volume
        '<rect x="24" y="64" width="144" height="202" rx="10" fill="var(--npc-svg-card)" stroke="var(--npc-line)" stroke-width="1.25"/>',
        '<text x="96" y="88" text-anchor="middle" fill="var(--npc-ink)" font-size="13" font-weight="600">ROI volume</text>',
        # Stacked axial slice plates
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
        # Highlighted SINGLE [CLS] token
        '<rect x="440" y="122" width="44" height="58" rx="6" fill="var(--npc-accent)" stroke="var(--npc-accent-ink)" stroke-width="1.2"/>',
        '<text x="462" y="149" text-anchor="middle" class="mono" fill="#FFFFFF" font-size="11" font-weight="600">[CLS]</text>',
        '<text x="462" y="166" text-anchor="middle" class="mono" fill="#FFFFFF" font-size="10">1 tok</text>',
        # Plus separator
        '<text x="494" y="156" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="14" font-weight="600">+</text>',
        # Patch tokens strip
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
        # Stacked encoder layers visual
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
        '<text x="770" y="322" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="10.8" font-weight="600">20 × 1,536 weights → Section 4</text>',
        # Arrow 4 -> 5
        '<line x1="875" y1="165" x2="901" y2="165" stroke="var(--npc-accent-ink)" stroke-width="1.6" marker-end="url(#doc-f3-arr-acc)"/>',
        # Box 5: Readout & Probability Gauge
        '<rect x="904" y="64" width="192" height="202" rx="10" fill="var(--npc-svg-card)" stroke="var(--npc-line)" stroke-width="1.25"/>',
        '<text x="1000" y="88" text-anchor="middle" fill="var(--npc-ink)" font-size="13" font-weight="600">Readout & decision</text>',
        '<rect x="920" y="104" width="160" height="44" rx="6" fill="var(--npc-svg-card-alt)" stroke="var(--npc-line)" stroke-width="1"/>',
        '<text x="1000" y="122" text-anchor="middle" fill="var(--npc-ink)" font-size="11" font-weight="500">Final [CLS] → Linear</text>',
        '<text x="1000" y="139" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10.6">p = sigmoid(z)</text>',
        # Probability gauge inside Box 5
        '<text x="1000" y="170" text-anchor="middle" fill="var(--npc-ink)" font-size="11" font-weight="600">Malignancy probability</text>',
        '<rect x="922" y="180" width="78" height="14" rx="4" fill="var(--npc-svg-neg-soft)"/>',
        '<rect x="1000" y="180" width="78" height="14" rx="4" fill="var(--npc-svg-pos-soft)"/>',
        # 40-60% borderline zone
        '<rect x="984" y="178" width="32" height="18" fill="var(--npc-warn)" fill-opacity="0.28" stroke="var(--npc-warn)" stroke-width="1" stroke-dasharray="2 2"/>',
        # 50% threshold line
        '<line x1="1000" y1="175" x2="1000" y2="199" stroke="var(--npc-ink)" stroke-width="2"/>',
        '<text x="922" y="211" class="mono" fill="var(--npc-neg)" font-size="10" font-weight="600">0%</text>',
        '<text x="1000" y="211" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="10" font-weight="600">50%</text>',
        '<text x="1078" y="211" text-anchor="end" class="mono" fill="var(--npc-pos)" font-size="10" font-weight="600">100%</text>',
        '<text x="955" y="229" text-anchor="middle" fill="var(--npc-neg)" font-size="10">Not susp.</text>',
        '<text x="1045" y="229" text-anchor="middle" fill="var(--npc-pos)" font-size="10">Suspicious</text>',
        '<text x="1000" y="250" text-anchor="middle" fill="var(--npc-warn)" font-size="10.2" font-weight="500">40–60% borderline band</text>',
        # Bottom inset panel: Optional L<->R mirror logit averaging
        '<rect x="24" y="348" width="1072" height="78" rx="10" fill="var(--npc-svg-card)" stroke="var(--npc-line)" stroke-width="1.2"/>',
        '<rect x="40" y="366" width="180" height="42" rx="6" fill="var(--npc-svg-card-alt)" stroke="var(--npc-line)" stroke-width="1"/>',
        '<text x="130" y="384" text-anchor="middle" fill="var(--npc-ink)" font-size="11.5" font-weight="600">Optional L↔R Mirror TTA</text>',
        '<text x="130" y="399" text-anchor="middle" class="mono" fill="var(--npc-muted)" font-size="10.2">~2× runtime · 0 extra VRAM</text>',
        # Original + Mirrored mini pills
        '<rect x="244" y="362" width="154" height="22" rx="5" fill="var(--npc-svg-card-alt)" stroke="var(--npc-line)" stroke-width="1"/>',
        '<text x="321" y="377" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="10.8">Original ROI → z_orig</text>',
        '<rect x="244" y="390" width="154" height="22" rx="5" fill="var(--npc-svg-card-alt)" stroke="var(--npc-line)" stroke-width="1"/>',
        '<text x="321" y="405" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="10.8">Mirrored ROI → z_flip</text>',
        '<path d="M 400 373 H 416 V 401 H 400" fill="none" stroke="var(--npc-muted)" stroke-width="1.3"/>',
        '<line x1="416" y1="387" x2="438" y2="387" stroke="var(--npc-muted)" stroke-width="1.4" marker-end="url(#doc-f3-arr)"/>',
        '<rect x="442" y="366" width="236" height="42" rx="6" fill="var(--npc-svg-accent-soft)" stroke="var(--npc-accent-ink)" stroke-width="1.1"/>',
        '<text x="560" y="384" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="11.5" font-weight="600">z̄ = ½ (z_orig + z_flip)</text>',
        '<text x="560" y="400" text-anchor="middle" class="mono" fill="var(--npc-accent-ink)" font-size="10.5">p = sigmoid(z̄)</text>',
        '<text x="706" y="378" fill="var(--npc-ink)" font-size="11.6" font-weight="600">Symmetric scoring benefits</text>',
        '<text x="706" y="395" fill="var(--npc-muted)" font-size="11">Reduces laterality bias &amp; airway false positives;</text>',
        '<text x="706" y="411" fill="var(--npc-muted)" font-size="11">also merges flip-aligned attention maps when enabled.</text>',
    ])

    return _svg_wrap(
        "".join(parts),
        width=1120,
        height=448,
        aria_label=(
            "rAIdiologist forward pass: 320 by 320 by 25 ROI volume encoded by SWRAN_Block 2.5D CNN "
            "and AdaptiveMaxPool 8 by 8 into 1,536 patch vectors, prepended with a single CLS query token "
            "for 1,537 tokens total, processed by a 20-layer Transformer Encoder with d_model 2048 and 32 heads, "
            "and mapped via LayerNorm and Linear readout with sigmoid to malignancy probability versus a 50 percent "
            "threshold, plus optional L-R mirror logit averaging."
        ),
    )


def build_attention_pipeline_svg() -> str:
    """Figure 4: Extracting [CLS] -> Patch attention weights and rendering overlays."""
    defs = (
        "<defs>"
        + _arrow_marker_def("doc-f4-arr", "var(--npc-muted)")
        + _arrow_marker_def("doc-f4-arr-cyan", "var(--npc-cyan)")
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
    steps = [
        (24, "1 · Extract weights", "20 layers · 32 heads avg", "[CLS] → Patch row", "20 × 1,536"),
        (242, "2 · Reshape 3D", "Undo sequence flatten", "8 × 8 × 24 patches", "20 × 8 × 8 × 24"),
        (460, "3 · Reduce layers", "User-selectable mode", "Mean / Max / Layer k", "8 × 8 × 24"),
        (678, "4 · Resample ROI", "Standard or D1 Exact-RF", "Map back to axial px", "320 × 320 × 25"),
        (896, "5 · Scale & overlay", "Case-wide min-max", "LUT + α + cyan contour", "[0 – 255] uint8"),
    ]
    parts = [
        defs,
        '<rect x="0" y="0" width="1120" height="264" rx="8" fill="var(--npc-bg)" fill-opacity="0.35"/>',
        '<text x="24" y="32" fill="var(--npc-ink)" font-size="15" font-weight="600">From Transformer self-attention weights to PACS overlay</text>',
        '<text x="1096" y="32" text-anchor="end" class="mono" fill="var(--npc-muted)" font-size="11">Relative within-case focus · independent of score</text>',
    ]
    for idx, (x, title, sub1, sub2, shape) in enumerate(steps):
        stroke = "var(--npc-cyan)" if idx == 4 else "var(--npc-line)"
        bg = "var(--npc-svg-cyan-soft)" if idx == 4 else "var(--npc-svg-card)"
        parts.append(
            f'<rect x="{x}" y="52" width="196" height="114" rx="10" fill="{bg}" stroke="{stroke}" stroke-width="1.25"/>'
        )
        parts.append(
            f'<text x="{x + 14}" y="76" fill="var(--npc-ink)" font-size="13" font-weight="600">{html.escape(title)}</text>'
        )
        parts.append(
            f'<text x="{x + 14}" y="96" fill="var(--npc-muted)" font-size="11.2">{html.escape(sub1)}</text>'
        )
        parts.append(
            f'<text x="{x + 14}" y="114" fill="var(--npc-ink)" font-size="11.2" font-weight="500">{html.escape(sub2)}</text>'
        )
        parts.append(
            f'<rect x="{x + 12}" y="130" width="172" height="24" rx="5" fill="var(--npc-surface-2)" stroke="var(--npc-line)" stroke-width="0.9"/>'
        )
        parts.append(
            f'<text x="{x + 98}" y="146" text-anchor="middle" class="mono" fill="var(--npc-ink)" font-size="10.8" font-weight="600">{html.escape(shape)}</text>'
        )
        if idx < len(steps) - 1:
            m_id = "doc-f4-arr-cyan" if idx == 3 else "doc-f4-arr"
            col = "var(--npc-cyan)" if idx == 3 else "var(--npc-muted)"
            parts.append(
                f'<line x1="{x + 198}" y1="109" x2="{steps[idx + 1][0] - 3}" y2="109" stroke="{col}" stroke-width="1.6" marker-end="url(#{m_id})"/>'
            )

    # Bottom perceptual LUT colourbar preview strip
    parts.extend([
        '<rect x="24" y="184" width="1072" height="64" rx="8" fill="var(--npc-svg-card)" stroke="var(--npc-line)" stroke-width="1"/>',
        '<text x="42" y="206" fill="var(--npc-ink)" font-size="12" font-weight="600">Client-side perceptual LUTs in PACS viewer</text>',
        '<text x="42" y="226" fill="var(--npc-muted)" font-size="11">Threshold slider hides low values (transparent below lo; full peak at hi).</text>',
        # Turbo bar
        '<text x="478" y="206" class="mono" fill="var(--npc-ink)" font-size="11" font-weight="600">Turbo (default)</text>',
        '<rect x="478" y="213" width="184" height="14" rx="4" fill="url(#doc-f4-turbo)" stroke="var(--npc-line)" stroke-width="0.8"/>',
        '<text x="478" y="240" class="mono" fill="var(--npc-muted)" font-size="9.8">0 (low)</text>',
        '<text x="662" y="240" text-anchor="end" class="mono" fill="var(--npc-muted)" font-size="9.8">255 (peak)</text>',
        # Inferno bar
        '<text x="688" y="206" class="mono" fill="var(--npc-ink)" font-size="11" font-weight="600">Inferno</text>',
        '<rect x="688" y="213" width="184" height="14" rx="4" fill="url(#doc-f4-inferno)" stroke="var(--npc-line)" stroke-width="0.8"/>',
        '<text x="688" y="240" class="mono" fill="var(--npc-muted)" font-size="9.8">0 (low)</text>',
        '<text x="872" y="240" text-anchor="end" class="mono" fill="var(--npc-muted)" font-size="9.8">255 (peak)</text>',
        # JET bar
        '<text x="898" y="206" class="mono" fill="var(--npc-ink)" font-size="11" font-weight="600">JET</text>',
        '<rect x="898" y="213" width="180" height="14" rx="4" fill="url(#doc-f4-jet)" stroke="var(--npc-line)" stroke-width="0.8"/>',
        '<text x="898" y="240" class="mono" fill="var(--npc-muted)" font-size="9.8">0 (low)</text>',
        '<text x="1078" y="240" text-anchor="end" class="mono" fill="var(--npc-muted)" font-size="9.8">255 (peak)</text>',
    ])

    return _svg_wrap(
        "".join(parts),
        width=1120,
        height=264,
        aria_label=(
            "Self-attention map construction: extract CLS to Patch weights across 20 layers, "
            "reshape to 20 by 8 by 8 by 24, reduce via mean, max, or single layer, resample to "
            "320 by 320 by 25, scale case-wide min-max to 0-255, and render with Turbo, Inferno, or JET LUT."
        ),
    )


def build_attention_modes_svg() -> str:
    """Figure 5: Exact 3-way resolution grid comparison on 320x320 axial slice."""
    scale = 180.0 / 320.0
    rf_centers = [32, 64, 96, 128, 192, 224, 256, 288]
    d1_interpolated = {(0, 4), (0, 9), (4, 0), (4, 5), (5, 4), (5, 9), (9, 0), (9, 5)}

    defs = (
        '<defs>'
        '<pattern id="doc-f5-hatch" width="6" height="6" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">'
        '<rect width="6" height="6" fill="var(--npc-svg-warn-soft)" fill-opacity="0.72"/>'
        '<line x1="0" y1="0" x2="0" y2="6" stroke="var(--npc-warn)" stroke-width="1.6" opacity="0.85"/>'
        '</pattern>'
        '</defs>'
    )

    parts = [
        defs,
        '<rect x="0" y="0" width="1120" height="456" rx="8" fill="var(--npc-bg)" fill-opacity="0.35"/>',
        '<text x="24" y="32" fill="var(--npc-ink)" font-size="15" font-weight="600">Attention resolution grid comparison on 320 × 320 axial slice</text>',
        '<text x="1096" y="32" text-anchor="end" class="mono" fill="var(--npc-muted)" font-size="11">Matches PACS viewer resolution grid overlay</text>',
    ]

    panels = [
        (
            24,
            "Standard 8×8",
            "dual_crop = False",
            "var(--npc-line)",
            "var(--npc-muted)",
            "std",
            [
                ("Cell size", "40 × 40 px"),
                ("RF coverage", "64 pts (64 px gap)"),
                ("Score path", "Unshifted (0,0)"),
                ("Compute", "1× pass"),
            ],
        ),
        (
            388,
            "Enhanced D1 (±16 px Exact-RF)",
            "dual_crop = True",
            "var(--npc-accent-ink)",
            "var(--npc-accent-ink)",
            "d1",
            [
                ("Cell size", "32 × 32 px"),
                ("RF coverage", "92 / 100 direct RF"),
                ("Score path", "Locked (0,0) · 0 drift"),
                ("Compute", "~3× runtime · 0 VRAM+"),
            ],
        ),
        (
            752,
            "D1 + L↔R Merge",
            "dual_crop = True, lr_merge = True",
            "var(--npc-cyan)",
            "var(--npc-cyan)",
            "d1_lr",
            [
                ("Cell size", "32 × 32 px"),
                ("RF coverage", "100 / 100 direct RF"),
                ("Score path", "L↔R averaged logit"),
                ("Compute", "~6× runtime · 0 VRAM+"),
            ],
        ),
    ]

    card_w = 344
    card_y = 50
    card_h = 348
    grid_sz = 180.0

    for x, title, flag, border_col, tag_col, mode, specs in panels:
        gx = x + (card_w - grid_sz) / 2.0
        gy = card_y + 62
        parts.append(
            f'<rect x="{x}" y="{card_y}" width="{card_w}" height="{card_h}" rx="10" '
            f'fill="var(--npc-svg-card)" stroke="{border_col}" stroke-width="1.35"/>'
        )
        parts.append(
            f'<text x="{x + 18}" y="{card_y + 28}" fill="var(--npc-ink)" font-size="14" font-weight="600">{html.escape(title)}</text>'
        )
        parts.append(
            f'<text x="{x + 18}" y="{card_y + 46}" class="mono" fill="{tag_col}" font-size="10.8" font-weight="500">{html.escape(flag)}</text>'
        )
        # Viewport base frame
        parts.append(
            f'<rect x="{gx:.1f}" y="{gy:.1f}" width="{grid_sz:.1f}" height="{grid_sz:.1f}" rx="3" '
            f'fill="var(--npc-svg-card-alt)" stroke="var(--npc-line)" stroke-width="1.1"/>'
        )

        if mode == "std":
            cell_px = grid_sz / 8.0
            # Highlight 64 px midline gap band (128..192 px)
            gap_lo = 128.0 * scale
            gap_w = 64.0 * scale
            parts.append(
                f'<rect x="{gx + gap_lo:.2f}" y="{gy:.1f}" width="{gap_w:.2f}" height="{grid_sz:.1f}" '
                f'fill="var(--npc-svg-warn-soft)" fill-opacity="0.62"/>'
            )
            parts.append(
                f'<rect x="{gx:.1f}" y="{gy + gap_lo:.2f}" width="{grid_sz:.1f}" height="{gap_w:.2f}" '
                f'fill="var(--npc-svg-warn-soft)" fill-opacity="0.62"/>'
            )
            # Uniform 8x8 grid lines
            for i in range(1, 8):
                pos = i * cell_px
                parts.append(
                    f'<line x1="{gx + pos:.2f}" y1="{gy:.1f}" x2="{gx + pos:.2f}" y2="{gy + grid_sz:.1f}" '
                    f'stroke="var(--npc-svg-grid)" stroke-width="1"/>'
                )
                parts.append(
                    f'<line x1="{gx:.1f}" y1="{gy + pos:.2f}" x2="{gx + grid_sz:.1f}" y2="{gy + pos:.2f}" '
                    f'stroke="var(--npc-svg-grid)" stroke-width="1"/>'
                )
            # Dashed amber borders for 64 px gap
            for gp in (128.0 * scale, 192.0 * scale):
                parts.append(
                    f'<line x1="{gx + gp:.2f}" y1="{gy:.1f}" x2="{gx + gp:.2f}" y2="{gy + grid_sz:.1f}" '
                    f'stroke="var(--npc-warn)" stroke-width="1.2" stroke-dasharray="3 3"/>'
                )
                parts.append(
                    f'<line x1="{gx:.1f}" y1="{gy + gp:.2f}" x2="{gx + grid_sz:.1f}" y2="{gy + gp:.2f}" '
                    f'stroke="var(--npc-warn)" stroke-width="1.2" stroke-dasharray="3 3"/>'
                )
            # True AdaptiveMaxPool RF center dots
            for cx_mm in rf_centers:
                for cy_mm in rf_centers:
                    parts.append(
                        f'<circle cx="{gx + cx_mm * scale:.2f}" cy="{gy + cy_mm * scale:.2f}" r="2" '
                        f'fill="var(--npc-muted)"/>'
                    )
            # Midline gap callout label pill
            parts.append(
                f'<rect x="{gx + grid_sz / 2 - 43:.1f}" y="{gy + grid_sz / 2 - 11:.1f}" width="86" height="22" rx="4" '
                f'fill="var(--npc-surface)" stroke="var(--npc-warn)" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{gx + grid_sz / 2:.1f}" y="{gy + grid_sz / 2 + 4:.1f}" text-anchor="middle" '
                f'class="mono" fill="var(--npc-warn)" font-size="10.2" font-weight="600">64 px gap</text>'
            )
        else:
            cell_px = grid_sz / 10.0
            for xi in range(10):
                for yi in range(10):
                    cx0 = gx + xi * cell_px
                    cy0 = gy + yi * cell_px
                    if mode == "d1" and (xi, yi) in d1_interpolated:
                        fill_val = "url(#doc-f5-hatch)"
                        dot_col = None
                    elif mode == "d1":
                        fill_val = "var(--npc-svg-accent-soft)"
                        dot_col = "var(--npc-accent-ink)"
                    else:
                        fill_val = "var(--npc-svg-cyan-soft)"
                        dot_col = "var(--npc-cyan)"
                    parts.append(
                        f'<rect x="{cx0:.2f}" y="{cy0:.2f}" width="{cell_px:.2f}" height="{cell_px:.2f}" '
                        f'fill="{fill_val}" stroke="var(--npc-svg-grid)" stroke-width="0.9"/>'
                    )
                    if dot_col is not None:
                        parts.append(
                            f'<circle cx="{cx0 + cell_px / 2:.2f}" cy="{cy0 + cell_px / 2:.2f}" r="1.85" '
                            f'fill="{dot_col}" opacity="0.88"/>'
                        )
            # Re-outline interpolated cells in D1 for immediate visual pop
            if mode == "d1":
                for xi, yi in sorted(d1_interpolated):
                    cx0 = gx + xi * cell_px
                    cy0 = gy + yi * cell_px
                    parts.append(
                        f'<rect x="{cx0 + 0.5:.2f}" y="{cy0 + 0.5:.2f}" width="{cell_px - 1:.2f}" height="{cell_px - 1:.2f}" '
                        f'fill="none" stroke="var(--npc-warn)" stroke-width="1.25"/>'
                    )

        # Crisp border around viewport
        parts.append(
            f'<rect x="{gx:.1f}" y="{gy:.1f}" width="{grid_sz:.1f}" height="{grid_sz:.1f}" rx="3" '
            f'fill="none" stroke="{border_col}" stroke-width="1.2"/>'
        )
        # Axis labels
        parts.append(
            f'<text x="{gx + grid_sz / 2:.1f}" y="{gy + grid_sz + 14:.1f}" text-anchor="middle" '
            f'class="mono" fill="var(--npc-muted)" font-size="9.8">320 px (patient L↔R)</text>'
        )

        # Spec rows below grid
        sy0 = gy + grid_sz + 30
        parts.append(
            f'<line x1="{x + 18}" y1="{sy0 - 10}" x2="{x + card_w - 18}" y2="{sy0 - 10}" stroke="var(--npc-line)" stroke-width="1"/>'
        )
        for ri, (k, v) in enumerate(specs):
            ry = sy0 + 6 + ri * 17
            parts.append(f'<text x="{x + 18}" y="{ry}" fill="var(--npc-muted)" font-size="11">{html.escape(k)}</text>')
            parts.append(
                f'<text x="{x + card_w - 18}" y="{ry}" text-anchor="end" class="mono" fill="var(--npc-ink)" font-size="11" font-weight="500">{html.escape(v)}</text>'
            )

    # Legend bar
    parts.extend([
        '<rect x="24" y="410" width="1072" height="32" rx="7" fill="var(--npc-surface-2)" stroke="var(--npc-line)" stroke-width="1"/>',
        '<rect x="44" y="419" width="14" height="14" rx="2" fill="var(--npc-svg-accent-soft)" stroke="var(--npc-accent-ink)" stroke-width="1"/>',
        '<text x="65" y="430" fill="var(--npc-muted)" font-size="11">Direct RF cell (D1)</text>',
        '<rect x="218" y="419" width="14" height="14" rx="2" fill="var(--npc-svg-cyan-soft)" stroke="var(--npc-cyan)" stroke-width="1"/>',
        '<text x="239" y="430" fill="var(--npc-muted)" font-size="11">Direct RF cell (D1 + L↔R, 100/100)</text>',
        '<rect x="488" y="419" width="14" height="14" rx="2" fill="url(#doc-f5-hatch)" stroke="var(--npc-warn)" stroke-width="1"/>',
        '<text x="509" y="430" fill="var(--npc-muted)" font-size="11">Interpolated cell (8 off-diagonal in D1)</text>',
        '<rect x="780" y="419" width="14" height="14" rx="2" fill="var(--npc-svg-warn-soft)" stroke="var(--npc-warn)" stroke-width="1" stroke-dasharray="2 2"/>',
        '<text x="801" y="430" fill="var(--npc-muted)" font-size="11">64 px midline gap (8×8)</text>',
        '<circle cx="988" cy="426" r="3" fill="var(--npc-muted)"/>',
        '<text x="998" y="430" fill="var(--npc-muted)" font-size="11">Exact RF centre</text>',
    ])

    return _svg_wrap(
        "".join(parts),
        width=1120,
        height=456,
        aria_label=(
            "Three-way comparison of self-attention resolution grids on a 320 by 320 axial slice: "
            "Standard 8 by 8 with 40 by 40 px cells and a 64 px midline gap, "
            "Enhanced D1 plus-or-minus 16 px Exact-RF 10 by 10 grid with 92 of 100 direct RF cells "
            "and 8 off-diagonal interpolated cells, and D1 plus L-R Merge 10 by 10 grid achieving "
            "100 of 100 direct RF cells."
        ),
    )


def _render_modes_table() -> str:
    rows = [
        (
            "Standard 8×8",
            "Off / Off",
            "8×8",
            "40×40 px",
            "64 px midline gap",
            "Unshifted (0,0)",
            "1× pass",
            "warn",
        ),
        (
            "Standard + L↔R",
            "Off / On",
            "8×8",
            "40×40 px",
            "64 px gap (mirrored)",
            "L↔R averaged logit",
            "~2× runtime",
            "warn",
        ),
        (
            "D1 (±16 px Exact-RF)",
            "On / Off",
            "10×10",
            "32×32 px",
            "92 / 100 direct RF",
            "Locked (0,0) · 0 drift",
            "~3× runtime",
            "accent",
        ),
        (
            "D1 + L↔R Merge",
            "On / On",
            "10×10",
            "32×32 px",
            "100 / 100 direct RF",
            "L↔R averaged logit",
            "~6× runtime",
            "ok",
        ),
    ]
    body_rows = "".join(
        f'<tr>'
        f'<td><strong>{html.escape(name)}</strong></td>'
        f'<td class="npc-docs-mono muted">{html.escape(flags)}</td>'
        f'<td class="npc-docs-mono">{html.escape(grid)}</td>'
        f'<td class="npc-docs-mono">{html.escape(cell)}</td>'
        f'<td><span class="npc-docs-badge {badge}">{html.escape(cov)}</span></td>'
        f'<td class="muted">{html.escape(score)}</td>'
        f'<td class="npc-docs-mono muted">{html.escape(cost)}</td>'
        f'</tr>'
        for name, flags, grid, cell, cov, score, cost, badge in rows
    )
    return _compact_html(
        '<div class="npc-docs-table-wrap"><table class="npc-docs-table">'
        '<thead><tr>'
        '<th>Inference mode</th>'
        '<th>D1 / L↔R</th>'
        '<th>Grid</th>'
        '<th>Cell size</th>'
        '<th>Receptive-field coverage</th>'
        '<th>Score path</th>'
        '<th>Relative cost</th>'
        '</tr></thead>'
        f'<tbody>{body_rows}</tbody>'
        '</table></div>'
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
        '<div class="npc-docs-kicker">Architecture & clinical interpretation guide</div>'
        '<div class="npc-docs-title" role="heading" aria-level="2">How the NPC Detection Pipeline works</div>'
        '<p class="npc-docs-lead">'
        'A visual walkthrough of every stage from raw T2-weighted fat-suppressed MRI to tumour localisation, '
        'Transformer malignancy scoring, and self-attention visualisation inside the PACS viewer. '
        'All figures render offline using your active display theme.'
        '</p>'
        '<div class="npc-docs-nav">'
        '<a href="#sec-overview"><span class="npc-docs-nav-num">01</span>Pipeline overview</a>'
        '<a href="#sec-preprocess"><span class="npc-docs-nav-num">02</span>Normalise &amp; localise</a>'
        '<a href="#sec-decision"><span class="npc-docs-nav-num">03</span>Screening decision</a>'
        '<a href="#sec-attention"><span class="npc-docs-nav-num">04</span>Self-attention maps</a>'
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
            '<div id="sec-preprocess" class="npc-docs-section">'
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

    # Section 3: How the Screening Decision Is Derived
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
            "Hybrid 2.5D CNN + 20-layer Transformer scoring path with a single [CLS] query token (1 + 1,536 tokens) "
            "and optional L↔R mirror logit averaging.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        _compact_html(
            '<div class="npc-docs-grid-2">'
            '<div class="npc-docs-card">'
            '<div class="npc-docs-card-title">Threshold &amp; borderline caution band</div>'
            '<p class="npc-docs-card-text">Scores at or above <strong>50%</strong> are labelled <strong>Suspicious</strong>; '
            'scores below <strong>50%</strong> are labelled <strong>Not suspicious</strong>. Cases falling between '
            '<strong>40% and 60%</strong> display a borderline caution badge to prompt closer radiologist review.</p>'
            '</div>'
            '<div class="npc-docs-card">'
            '<div class="npc-docs-card-title">Optional L↔R mirror merge (symmetric TTA)</div>'
            '<p class="npc-docs-card-text">Evaluates both the original and patient left-right mirrored ROI, averaging '
            'their logits before applying sigmoid. This reduces laterality bias and airway edge false positives '
            'with zero extra VRAM.</p>'
            '</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )

    # Section 4: How the Self-Attention Map Is Built
    st.markdown(
        _compact_html(
            '<div id="sec-attention" class="npc-docs-section">'
            '<div class="npc-docs-sec-head">'
            '<span class="npc-docs-sec-num">04</span>'
            '<div class="npc-docs-sec-title">How the self-attention map is built</div>'
            '</div>'
            '<p class="npc-docs-body">'
            'At inference time, each of the 20 Transformer layers records the attention row from the '
            '<strong><code>[CLS]</code> query token to the 1,536 spatial patch tokens</strong> (averaged across 32 heads). '
            'Those weights are reshaped back to <code>8 × 8 × 24</code> patch space, reduced by <strong>Mean</strong>, '
            '<strong>Max</strong>, or a <strong>single layer (0–19)</strong>, resampled to <code>320 × 320 × 25</code>, '
            'and scaled <strong>min-max per case</strong> to <code>[0, 255]</code> inside the PACS viewer.'
            '</p>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        _figure_card(
            build_attention_pipeline_svg(),
            "Fig 4",
            "Extraction, 3D reshaping, layer reduction, resampling, and client-side Turbo, Inferno, or JET LUT overlay.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        _compact_html(
            '<p class="npc-docs-body">'
            'Because <code>SWRAN_Block</code> applies five stride-2 pools on a <code>320 × 320</code> slice '
            '(producing a <code>10 × 10</code> feature grid), PyTorch <code>AdaptiveMaxPool(10 → 8)</code> places '
            'receptive-field centres at <code>[32, 64, 96, 128, 192, 224, 256, 288]</code> px—leaving a '
            '<strong>64 px gap across the midline</strong> in standard single-pass inference. '
            '<strong>Enhanced D1 (±16 px Exact-RF)</strong> closes that gap using two replicate-padded shifted passes '
            'while locking the malignancy probability to the validated unshifted <code>(0, 0)</code> pass.'
            '</p>'
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        _figure_card(
            build_attention_modes_svg(),
            "Fig 5",
            "Comparison of Standard 8×8, Enhanced D1 (±16 px Exact-RF, 92/100 direct RF cells), "
            "and D1 + L↔R Merge (100/100 direct RF cells) on a 320×320 axial slice.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(_render_modes_table(), unsafe_allow_html=True)

    st.markdown(
        _compact_html(
            '<div class="npc-docs-callout">'
            '<div>'
            '<div class="npc-docs-callout-title">Reading attention maps safely</div>'
            '<p class="npc-docs-callout-text">'
            'Self-attention colours are min-max normalised independently for each case and never depend on the '
            'malignancy probability. A bright red region in a low-score scan marks where the model looked most '
            'closely inside that scan—not absolute tumour suspicion. Toggle <strong>Show attention resolution grid</strong> '
            'inside the viewer&rsquo;s <em>Attention Display Option</em> drawer to inspect the exact RF lattice.'
            '</p>'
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
        build_attention_modes_svg,
    )


def strip_html_tags(text: str) -> str:
    """Helper for text auditing (removes tags while preserving visible labels)."""
    return re.sub(r"<[^>]+>", " ", text)
