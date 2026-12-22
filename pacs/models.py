"""Shared data models and exceptions for PACS connectivity."""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


class PacsError(RuntimeError):
    """Base exception for all PACS operations."""


class PacsConnectionError(PacsError):
    """Raised when the PACS endpoint cannot be reached or fails at transport/TLS level."""


class PacsAuthError(PacsError):
    """Raised when PACS authentication or authorization fails (e.g., HTTP 401/403)."""


class PacsWriteDisabledError(PacsError):
    """Raised when write-back is attempted on a profile with allow_push=False."""


@dataclass
class HealthCheckResult:
    ok: bool
    profile: str
    protocol: str
    latency_ms: float
    message: str
    server_info: dict[str, Any] = field(default_factory=dict)


@dataclass
class StudySummary:
    study_instance_uid: str
    patient_id: str = ""
    patient_name: str = ""
    accession_number: str = ""
    study_date: str = ""
    study_description: str = ""
    modalities: list[str] = field(default_factory=list)
    num_series: int = 0
    body_part_examined: str = ""
    orthanc_id: Optional[str] = None


@dataclass
class SeriesSummary:
    study_instance_uid: str
    series_instance_uid: str
    series_number: str = ""
    series_description: str = ""
    protocol_name: str = ""
    modality: str = ""
    num_instances: int = 0
    is_t2w_fs: bool = False
    body_part_examined: str = ""
    orthanc_id: Optional[str] = None
    t2w_fs_score: float = 0.0
    rank_tier: str = "unlikely"
    rank_reasons: list[str] = field(default_factory=list)
    plane: str = "unknown"
    is_post_contrast: bool = False


@dataclass
class PullResult:
    study_instance_uid: str
    series_instance_uid: str
    dicom_dir: Path
    files: list[Path]
    series: Optional[SeriesSummary] = None
    ephemeral: bool = True
    extracted_contrast: str = ""
    original_file_count: int = 0
    _cleanup_dir: Optional[Path] = field(default=None, repr=False, compare=False)

    def cleanup(self) -> None:
        """Remove the pull directory (and any extracted subdir) cleanly when ephemeral."""
        if not self.ephemeral:
            return
        root = self._cleanup_dir
        if root and Path(root).exists():
            shutil.rmtree(root, ignore_errors=True)
        if self.dicom_dir and Path(self.dicom_dir).exists():
            shutil.rmtree(self.dicom_dir, ignore_errors=True)

    def __enter__(self) -> "PullResult":
        return self

    def __exit__(self, *args: Any) -> None:
        self.cleanup()


@dataclass
class PushResult:
    ok: bool
    pushed_count: int
    sop_instance_uids: list[str] = field(default_factory=list)
    series_descriptions: list[str] = field(default_factory=list)
    message: str = ""
    dry_run: bool = False


@dataclass
class WorklistItem:
    study_instance_uid: str
    series_instance_uids: list[str]
    dicom_dir: Path
    status: str  # "receiving" | "ready" | "screening" | "completed" | "failed"
    received_instances: int
    has_t2w_fs: bool
    created_at: float
    updated_at: float
    patient_id_redacted: str = ""
    error: Optional[str] = None
