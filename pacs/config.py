"""Configuration loader for PACS connection profiles."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Optional

import yaml

from pacs.models import PacsError
from pacs.phi import get_pacs_logger

_logger = get_pacs_logger(__name__)

VALID_PROTOCOLS = frozenset({"hybrid", "dicomweb", "orthanc_rest", "dimse", "mock"})
VALID_RETRIEVE_METHODS = frozenset({"c-get", "c-move"})


def _resolve_secret(value: str) -> str:
    if not value:
        return ""
    text = str(value)
    if text.startswith("env:"):
        var_name = text[4:].strip()
        return os.environ.get(var_name, "") if var_name else ""
    return text


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in {"1", "true", "yes", "on"}:
        return True
    if s in {"0", "false", "no", "off"}:
        return False
    return default


@dataclass
class PacsProfile:
    name: str
    protocol: str = "hybrid"          # "hybrid" | "dicomweb" | "orthanc_rest" | "dimse" | "mock"
    host: str = "127.0.0.1"
    dimse_port: int = 4242
    ae_title: str = "ORTHANC"
    calling_ae_title: str = "NPC_SCREEN"
    http_url: str = ""                # e.g. "http://127.0.0.1:8042" or "https://host/orthanc"
    dicomweb_prefix: str = "/dicom-web"
    username: str = ""                # supports "env:VAR_NAME"
    password: str = field(default="", repr=False)       # supports "env:VAR_NAME"
    bearer_token: str = field(default="", repr=False)   # supports "env:VAR_NAME"
    verify_tls: bool = True
    ca_bundle: Optional[str] = None
    timeout_s: float = 15.0
    retrieve_method: str = "c-get"    # "c-get" | "c-move"
    c_move_port: int = 11113
    allow_push: bool = False          # STRICT DEFAULT FALSE — explicit opt-in!
    push_series_prefix: str = "AI NPC Research"
    scp_port: int = 11112
    scp_ae_title: str = "NPC_SCREEN"

    def __post_init__(self) -> None:
        self.protocol = (self.protocol or "hybrid").strip().lower()
        if self.protocol not in VALID_PROTOCOLS:
            raise PacsError(
                f"Invalid PACS protocol {self.protocol!r} for profile {self.name!r}; "
                f"expected one of {sorted(VALID_PROTOCOLS)}"
            )
        self.retrieve_method = (self.retrieve_method or "c-get").strip().lower()
        if self.retrieve_method not in VALID_RETRIEVE_METHODS:
            raise PacsError(
                f"Invalid retrieve_method {self.retrieve_method!r} for profile {self.name!r}; "
                f"expected one of {sorted(VALID_RETRIEVE_METHODS)}"
            )
        self.dimse_port = int(self.dimse_port)
        self.c_move_port = int(self.c_move_port)
        self.scp_port = int(self.scp_port)
        self.timeout_s = float(self.timeout_s)
        self.verify_tls = _parse_bool(self.verify_tls, True)
        self.allow_push = _parse_bool(self.allow_push, False)
        if self.http_url:
            self.http_url = self.http_url.rstrip("/")
        if self.dicomweb_prefix and not self.dicomweb_prefix.startswith("/"):
            self.dicomweb_prefix = "/" + self.dicomweb_prefix

    def resolved_username(self) -> str:
        return _resolve_secret(self.username)

    def resolved_password(self) -> str:
        return _resolve_secret(self.password)

    def resolved_bearer_token(self) -> str:
        return _resolve_secret(self.bearer_token)


def default_config_paths() -> list[Path]:
    """Return candidate PACS YAML config paths in resolution order."""
    paths: list[Path] = []
    env_cfg = os.environ.get("NPC_PACS_CONFIG", "").strip()
    if env_cfg:
        paths.append(Path(env_cfg).expanduser())
    paths.append(Path.cwd() / "pacs.local.yaml")
    paths.append(Path.home() / ".config" / "npc-pipeline" / "pacs.yaml")
    return paths


def _normalize_profile_mapping(data: dict[str, Any]) -> dict[str, Any]:
    """Accept both flat PacsProfile keys and nested dimse/http/auth sections from pacs.example.yaml."""
    flat: dict[str, Any] = {}
    dimse = data.get("dimse")
    if isinstance(dimse, dict):
        if dimse.get("host") is not None:
            flat["host"] = dimse["host"]
        if dimse.get("port") is not None:
            flat["dimse_port"] = dimse["port"]
        if dimse.get("remote_ae_title") is not None:
            flat["ae_title"] = dimse["remote_ae_title"]
        if dimse.get("tls_ca_cert") is not None:
            flat["ca_bundle"] = dimse["tls_ca_cert"]
    http = data.get("http")
    if isinstance(http, dict):
        if http.get("base_url") is not None:
            flat["http_url"] = http["base_url"]
        if http.get("dicomweb_root") is not None:
            flat["dicomweb_prefix"] = http["dicomweb_root"]
        if http.get("verify_tls") is not None:
            flat["verify_tls"] = http["verify_tls"]
        if http.get("timeout_s") is not None:
            flat["timeout_s"] = http["timeout_s"]
    auth = data.get("auth")
    if isinstance(auth, dict):
        for k in ("username", "password", "bearer_token"):
            if auth.get(k) is not None:
                flat[k] = auth[k]

    aliases = {
        "local_ae_title": "calling_ae_title",
        "local_scp_port": "scp_port",
        "series_prefix": "push_series_prefix",
    }
    ignored_meta = {"dimse", "http", "auth", "description", "ephemeral_pull_dir", "redact_phi_logs"}
    for k, v in data.items():
        if k in ignored_meta:
            continue
        target_key = aliases.get(k, k)
        if target_key == "protocol" and isinstance(v, str) and v.strip().lower() == "orthanc":
            v = "orthanc_rest"
        flat[target_key] = v
    return flat


def _build_profile_from_mapping(name: str, data: dict[str, Any]) -> PacsProfile:
    normalized = _normalize_profile_mapping(data)
    valid_fields = {f.name for f in fields(PacsProfile)} - {"name"}
    kwargs: dict[str, Any] = {}
    unknown: list[str] = []
    for k, v in normalized.items():
        if k in valid_fields:
            if v is not None:
                kwargs[k] = v
        else:
            unknown.append(k)
    if unknown:
        _logger.warning("Ignoring unknown PACS config keys for profile %s: %s", name, ", ".join(sorted(unknown)))
    return PacsProfile(name=name, **kwargs)


def _load_yaml_config(path: Path) -> tuple[dict[str, PacsProfile], Optional[str]]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PacsError(f"Failed to read PACS config {path}: {exc}") from exc

    if raw is None:
        return {}, None
    if not isinstance(raw, dict):
        raise PacsError(f"PACS config {path} must define a YAML mapping.")

    default_profile = raw.get("default_profile")
    if isinstance(raw.get("profiles"), dict):
        entries = raw["profiles"]
    else:
        entries = {k: v for k, v in raw.items() if k != "default_profile"}

    profiles: dict[str, PacsProfile] = {}
    for prof_name, prof_data in entries.items():
        if not isinstance(prof_data, dict):
            raise PacsError(f"Profile {prof_name!r} in {path} must be a mapping.")
        profiles[str(prof_name)] = _build_profile_from_mapping(str(prof_name), prof_data)
    return profiles, str(default_profile) if default_profile else None


def _env_var_profile() -> Optional[PacsProfile]:
    host = os.environ.get("NPC_PACS_HOST", "").strip()
    http_url = os.environ.get("NPC_PACS_HTTP_URL", "").strip()
    if not host and not http_url:
        return None

    explicit_proto = os.environ.get("NPC_PACS_PROTOCOL", "").strip().lower()
    if explicit_proto:
        protocol = explicit_proto
    elif http_url and not host:
        protocol = "dicomweb"
    else:
        protocol = "hybrid"

    name = os.environ.get("NPC_PACS_PROFILE_NAME", "env").strip() or "env"
    kwargs: dict[str, Any] = {
        "name": name,
        "protocol": protocol,
        "host": host or "127.0.0.1",
        "http_url": http_url,
    }

    str_map = {
        "NPC_PACS_AE_TITLE": "ae_title",
        "NPC_PACS_CALLING_AE_TITLE": "calling_ae_title",
        "NPC_PACS_DICOMWEB_PREFIX": "dicomweb_prefix",
        "NPC_PACS_USERNAME": "username",
        "NPC_PACS_PASSWORD": "password",
        "NPC_PACS_BEARER_TOKEN": "bearer_token",
        "NPC_PACS_CA_BUNDLE": "ca_bundle",
        "NPC_PACS_RETRIEVE_METHOD": "retrieve_method",
        "NPC_PACS_PUSH_SERIES_PREFIX": "push_series_prefix",
        "NPC_PACS_SCP_AE_TITLE": "scp_ae_title",
    }
    for env_key, attr in str_map.items():
        val = os.environ.get(env_key)
        if val is not None and val != "":
            kwargs[attr] = val

    int_map = {
        "NPC_PACS_DIMSE_PORT": "dimse_port",
        "NPC_PACS_C_MOVE_PORT": "c_move_port",
        "NPC_PACS_SCP_PORT": "scp_port",
    }
    for env_key, attr in int_map.items():
        val = os.environ.get(env_key, "").strip()
        if val:
            try:
                kwargs[attr] = int(val)
            except ValueError as exc:
                raise PacsError(f"Invalid integer for {env_key}: {val!r}") from exc

    timeout_val = os.environ.get("NPC_PACS_TIMEOUT_S", "").strip()
    if timeout_val:
        try:
            kwargs["timeout_s"] = float(timeout_val)
        except ValueError as exc:
            raise PacsError(f"Invalid float for NPC_PACS_TIMEOUT_S: {timeout_val!r}") from exc

    if "NPC_PACS_VERIFY_TLS" in os.environ:
        kwargs["verify_tls"] = _parse_bool(os.environ.get("NPC_PACS_VERIFY_TLS"), True)
    if "NPC_PACS_ALLOW_PUSH" in os.environ:
        kwargs["allow_push"] = _parse_bool(os.environ.get("NPC_PACS_ALLOW_PUSH"), False)

    return PacsProfile(**kwargs)


def _resolve_config_file(config_path: Optional[Path]) -> Optional[Path]:
    if config_path is not None:
        p = Path(config_path).expanduser()
        if not p.is_file():
            raise PacsError(f"PACS config file not found: {p}")
        return p
    for candidate in default_config_paths():
        if candidate.is_file():
            return candidate
    return None


def _load_profiles_and_default(
    config_path: Optional[Path] = None,
    *,
    include_mock: bool = True,
) -> tuple[dict[str, PacsProfile], Optional[str]]:
    profiles: dict[str, PacsProfile] = {}
    yaml_default: Optional[str] = None

    cfg_file = _resolve_config_file(config_path)
    if cfg_file is not None:
        yaml_profiles, yaml_default = _load_yaml_config(cfg_file)
        profiles.update(yaml_profiles)

    env_prof = _env_var_profile()
    if env_prof is not None:
        profiles[env_prof.name] = env_prof

    if include_mock and "mock" not in profiles:
        profiles["mock"] = PacsProfile(
            name="mock",
            protocol="mock",
            host="127.0.0.1",
            ae_title="MOCK_PACS",
            allow_push=True,
        )

    return profiles, yaml_default


def load_pacs_profiles(
    config_path: Optional[Path] = None,
    *,
    include_mock: bool = True,
) -> dict[str, PacsProfile]:
    """Load PACS profiles from YAML config, env vars, and optionally the built-in mock profile."""
    profiles, _ = _load_profiles_and_default(config_path=config_path, include_mock=include_mock)
    return profiles


def get_pacs_profile(
    name: Optional[str] = None,
    config_path: Optional[Path] = None,
) -> PacsProfile:
    """Resolve one PACS profile by explicit name, env/YAML default, or fallback to ``mock``."""
    profiles, yaml_default = _load_profiles_and_default(config_path=config_path, include_mock=True)

    if name is not None:
        if name not in profiles:
            avail = ", ".join(sorted(profiles)) or "(none)"
            raise PacsError(f"Unknown PACS profile {name!r}. Available profiles: {avail}")
        return profiles[name]

    env_selected = os.environ.get("NPC_PACS_PROFILE", "").strip()
    if env_selected:
        if env_selected not in profiles:
            avail = ", ".join(sorted(profiles)) or "(none)"
            raise PacsError(
                f"NPC_PACS_PROFILE={env_selected!r} not found. Available profiles: {avail}"
            )
        return profiles[env_selected]

    if yaml_default and yaml_default in profiles:
        return profiles[yaml_default]

    if "env" in profiles:
        return profiles["env"]

    for prof_name, prof in profiles.items():
        if prof_name != "mock":
            return prof

    return profiles["mock"]
