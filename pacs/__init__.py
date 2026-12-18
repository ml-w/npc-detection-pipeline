"""Pluggable PACS connectivity, C-STORE SCP receiver, and PHI-safe utilities."""
from __future__ import annotations

from typing import Any

from pacs.adapters import (
    DicomWebAdapter,
    DimseAdapter,
    HybridOrthancAdapter,
    MockPacsAdapter,
    PacsAdapter,
    create_pacs_client,
)
from pacs.config import (
    PacsProfile,
    default_config_paths,
    get_pacs_profile,
    load_pacs_profiles,
)
from pacs.models import (
    HealthCheckResult,
    PacsAuthError,
    PacsConnectionError,
    PacsError,
    PacsWriteDisabledError,
    PullResult,
    PushResult,
    SeriesSummary,
    StudySummary,
    WorklistItem,
)
from pacs.phi import (
    PhiRedactingFilter,
    get_pacs_logger,
    redact_phi_value,
    redact_study_dict,
)
from pacs.scp_listener import DicomReceiveSCP, ReceiveWorklist

__all__ = [
    "DicomReceiveSCP",
    "DicomWebAdapter",
    "DimseAdapter",
    "HealthCheckResult",
    "HybridOrthancAdapter",
    "MockPacsAdapter",
    "PacsAdapter",
    "PacsAuthError",
    "PacsConnectionError",
    "PacsError",
    "PacsProfile",
    "PacsWriteDisabledError",
    "PhiRedactingFilter",
    "PullResult",
    "PushResult",
    "ReceiveWorklist",
    "SeriesSummary",
    "StudySummary",
    "WorklistItem",
    "create_pacs_client",
    "default_config_paths",
    "get_pacs_logger",
    "get_pacs_profile",
    "load_pacs_profiles",
    "redact_phi_value",
    "redact_study_dict",
]

_OPTIONAL_EXPORT_SYMBOLS = frozenset({
    "export_pdf_encapsulated",
    "export_secondary_capture",
    "export_segmentation_dicom",
    "export_screening_artifacts",
})


def __getattr__(name: str) -> Any:
    if name in _OPTIONAL_EXPORT_SYMBOLS or name == "dicom_export":
        import importlib

        try:
            mod = importlib.import_module("pacs.dicom_export")
        except ImportError as exc:
            raise AttributeError(
                f"pacs.dicom_export is not available yet ({exc})"
            ) from exc
        if name == "dicom_export":
            return mod
        if hasattr(mod, name):
            return getattr(mod, name)
    raise AttributeError(f"module 'pacs' has no attribute {name!r}")
