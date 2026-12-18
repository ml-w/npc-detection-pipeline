"""Streamlit custom component bridge for the PACS client-memory volume & heatmap viewer."""

from pathlib import Path
from typing import Any, Optional

import streamlit.components.v1 as components

_COMPONENT_DIR = Path(__file__).resolve().parent

_pacs_viewer = components.declare_component(
    "npc_pacs_viewer",
    path=str(_COMPONENT_DIR),
)


def render_pacs_viewer(
    manifest: dict,
    *,
    theme: str = "dark",
    height: int = 760,
    key: Optional[str] = None,
) -> Any:
    """Render the self-contained PACS client-memory volume & attention viewer.

    Parameters
    ----------
    manifest:
        Case manifest dictionary returned by ``register_pacs_case(rid, res)``.
    theme:
        ``"dark"`` or ``"light"`` UI theme matching ``app_streamlit.py``.
    height:
        Initial iframe height hint in pixels (auto-resized via ``ResizeObserver``).
    key:
        Optional Streamlit widget key; defaults to ``f"pacs_{manifest['caseKey']}"``.
    """
    comp = components.declare_component(
        "npc_pacs_viewer",
        path=str(_COMPONENT_DIR),
    )
    resolved_theme = "light" if theme == "light" else "dark"
    resolved_key = key or f"pacs_{manifest['caseKey']}"
    return comp(
        manifest=manifest,
        theme=resolved_theme,
        height=int(height),
        key=resolved_key,
        default=None,
    )


__all__ = ["render_pacs_viewer"]
