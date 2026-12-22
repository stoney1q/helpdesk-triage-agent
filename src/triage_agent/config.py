"""Load and validate organisation settings from YAML files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import yaml

_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

MODEL_NAME_PLACEHOLDER = "REPLACE_WITH_MODEL_NAME_FROM_AI_STUDIO"
SUPPORTED_ORGS: tuple[str, ...] = ("glory_school", "ags")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ORGS_DIR = PROJECT_ROOT / "orgs"
DEFAULT_ASSETS_DIR = PROJECT_ROOT / "assets"
_HEX_COLOR_PATTERN = re.compile(r"\A#[0-9A-Fa-f]{6}\Z")

_STRING_FIELDS: tuple[str, ...] = (
    "org_id",
    "display_name",
    "knowledge_base_dir",
    "model_name",
    "it_contact_name",
    "it_contact_email",
    "database_path",
    "outbox_dir",
)
_BRANDING_COLOR_FIELDS: tuple[str, ...] = (
    "primary_color",
    "accent_color",
    "background_color",
    "text_color",
)
_BRANDING_REQUIRED_FIELDS: tuple[str, ...] = _BRANDING_COLOR_FIELDS + ("tagline", "logo_path")
_REQUIRED_FIELDS: tuple[str, ...] = _STRING_FIELDS + (
    "fallback_models",
    "max_kb_matches",
    "branding",
)


class ConfigError(ValueError):
    """Raised when an organisation configuration cannot be loaded or is invalid."""


@dataclass(frozen=True)
class OrgBranding:
    """Validated per-organisation visual branding settings (original demo values)."""

    primary_color: str
    accent_color: str
    background_color: str
    text_color: str
    tagline: str
    logo_path: Path


@dataclass(frozen=True)
class OrgConfig:
    """Typed settings for a single organisation."""

    org_id: str
    display_name: str
    knowledge_base_dir: Path
    model_name: str
    fallback_models: tuple[str, ...]
    it_contact_name: str
    it_contact_email: str
    database_path: Path
    outbox_dir: Path
    max_kb_matches: int
    branding: OrgBranding


def _read_yaml_mapping(config_path: Path) -> dict[str, Any]:
    """Read a YAML file and ensure its top-level structure is a mapping."""
    try:
        raw_text = config_path.read_text(encoding="utf-8")
        data = yaml.load(raw_text, Loader=_YAML_LOADER)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in configuration file '{config_path}': {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Could not read configuration file '{config_path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(
            f"Configuration file '{config_path}' must contain a YAML mapping of settings."
        )
    return data


def _require_non_empty_str(data: dict[str, Any], field: str, config_path: Path) -> str:
    """Return a validated non-empty string field."""
    value = data[field]
    if not isinstance(value, str):
        raise ConfigError(
            f"Field '{field}' in '{config_path}' must be a string, got {type(value).__name__}."
        )
    stripped = value.strip()
    if not stripped:
        raise ConfigError(f"Field '{field}' in '{config_path}' must not be empty.")
    return stripped


def _require_positive_int(data: dict[str, Any], field: str, config_path: Path) -> int:
    """Return a validated positive integer field, rejecting booleans."""
    value = data[field]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(
            f"Field '{field}' in '{config_path}' must be an integer, got {type(value).__name__}."
        )
    if value <= 0:
        raise ConfigError(f"Field '{field}' in '{config_path}' must be greater than zero.")
    return value


def _require_string_list(data: dict[str, Any], field: str, config_path: Path) -> tuple[str, ...]:
    """Return a validated tuple of non-empty strings from a YAML list field."""
    value = data[field]
    if not isinstance(value, list):
        raise ConfigError(
            f"Field '{field}' in '{config_path}' must be a list of strings, "
            f"got {type(value).__name__}."
        )
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(
                f"Every entry in '{field}' in '{config_path}' must be a non-empty string."
            )
        cleaned.append(item.strip())
    return tuple(cleaned)


def _validate_hex_color(value: Any, field: str, config_path: Path) -> str:
    """Validate a #RRGGBB hex colour string and return it uppercased."""
    if not isinstance(value, str) or not _HEX_COLOR_PATTERN.match(value.strip()):
        raise ConfigError(
            f"Field 'branding.{field}' in '{config_path}' must be a valid hex colour "
            f"in #RRGGBB format, got {value!r}."
        )
    return value.strip().upper()


def _validate_logo_path(raw_path: Any, config_path: Path, assets_dir: Path) -> Path:
    """Ensure logo_path is a relative path pointing to an existing file inside assets_dir."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ConfigError(
            f"Field 'branding.logo_path' in '{config_path}' must be a non-empty string."
        )
    candidate_rel = Path(raw_path.strip())
    if candidate_rel.is_absolute():
        raise ConfigError(
            f"Field 'branding.logo_path' in '{config_path}' must be a relative path "
            "inside the assets folder."
        )

    resolved_assets = Path(assets_dir).resolve()
    base_root = resolved_assets.parent
    resolved_logo = (base_root / candidate_rel).resolve()
    if not resolved_logo.is_relative_to(resolved_assets):
        raise ConfigError(
            f"Field 'branding.logo_path' ('{raw_path}') in '{config_path}' must stay "
            f"inside the assets folder ('{resolved_assets}')."
        )
    if not resolved_logo.is_file():
        raise ConfigError(
            f"Logo file for 'branding.logo_path' ('{raw_path}') in '{config_path}' "
            "was not found."
        )
    return candidate_rel


def _validate_branding(
    data: dict[str, Any],
    config_path: Path,
    assets_dir: Path,
) -> OrgBranding:
    """Validate the branding mapping and return an OrgBranding instance."""
    raw_branding = data["branding"]
    if not isinstance(raw_branding, dict):
        raise ConfigError(
            f"Field 'branding' in '{config_path}' must be a mapping of branding settings."
        )
    missing = [field for field in _BRANDING_REQUIRED_FIELDS if field not in raw_branding]
    if missing:
        joined = ", ".join(f"branding.{field}" for field in missing)
        raise ConfigError(f"Missing required field(s) in '{config_path}': {joined}.")

    colors = {
        field: _validate_hex_color(raw_branding[field], field, config_path)
        for field in _BRANDING_COLOR_FIELDS
    }
    tagline = _require_non_empty_str(raw_branding, "tagline", config_path)
    logo_path = _validate_logo_path(raw_branding["logo_path"], config_path, assets_dir)

    return OrgBranding(
        primary_color=colors["primary_color"],
        accent_color=colors["accent_color"],
        background_color=colors["background_color"],
        text_color=colors["text_color"],
        tagline=tagline,
        logo_path=logo_path,
    )


def _validate_org_data(
    data: dict[str, Any],
    org_name: str,
    config_path: Path,
    *,
    assets_dir: Path,
) -> OrgConfig:
    """Validate raw YAML settings and build an OrgConfig."""
    missing = [field for field in _REQUIRED_FIELDS if field not in data]
    if missing:
        joined = ", ".join(missing)
        raise ConfigError(f"Missing required field(s) in '{config_path}': {joined}.")

    strings = {field: _require_non_empty_str(data, field, config_path) for field in _STRING_FIELDS}
    if strings["org_id"] != org_name:
        raise ConfigError(
            f"Field 'org_id' ('{strings['org_id']}') in '{config_path}' "
            f"does not match requested organisation '{org_name}'."
        )

    fallback_models = _require_string_list(data, "fallback_models", config_path)
    max_kb_matches = _require_positive_int(data, "max_kb_matches", config_path)
    branding = _validate_branding(data, config_path, assets_dir)

    return OrgConfig(
        org_id=strings["org_id"],
        display_name=strings["display_name"],
        knowledge_base_dir=Path(strings["knowledge_base_dir"]),
        model_name=strings["model_name"],
        fallback_models=fallback_models,
        it_contact_name=strings["it_contact_name"],
        it_contact_email=strings["it_contact_email"],
        database_path=Path(strings["database_path"]),
        outbox_dir=Path(strings["outbox_dir"]),
        max_kb_matches=max_kb_matches,
        branding=branding,
    )


def load_org_config(
    org_name: str,
    orgs_dir: Path | None = None,
    *,
    assets_dir: Path | None = None,
) -> OrgConfig:
    """Load and validate the settings file for the given organisation name."""
    if not isinstance(org_name, str) or org_name not in SUPPORTED_ORGS:
        expected = ", ".join(SUPPORTED_ORGS)
        raise ConfigError(
            f"Unknown organisation '{org_name}'. Supported organisations: {expected}."
        )

    base_dir = DEFAULT_ORGS_DIR if orgs_dir is None else Path(orgs_dir)
    config_path = base_dir / f"{org_name}.yaml"
    if not config_path.is_file():
        raise ConfigError(
            f"Configuration file not found for organisation '{org_name}': {config_path}"
        )

    resolved_assets = DEFAULT_ASSETS_DIR if assets_dir is None else Path(assets_dir)
    data = _read_yaml_mapping(config_path)
    return _validate_org_data(data, org_name, config_path, assets_dir=resolved_assets)


def _is_placeholder_model(name: str) -> bool:
    """Return True if a model name is blank or still a placeholder."""
    stripped = name.strip()
    return (
        not stripped
        or stripped == MODEL_NAME_PLACEHOLDER
        or stripped.startswith("REPLACE_WITH_")
    )


def validate_model_name(config: OrgConfig) -> None:
    """Ensure the configured model names are not empty or still placeholders.

    Call this only when invoking the real Gemini API so offline tests and
    fake-model evaluation continue to work with placeholder values.
    """
    if _is_placeholder_model(config.model_name):
        raise ConfigError(
            f"Model name for '{config.org_id}' is still a placeholder ('{config.model_name}'). "
            f"Set 'model_name' in orgs/{config.org_id}.yaml using the current model name "
            "from Google AI Studio."
        )
    for fallback in config.fallback_models:
        if _is_placeholder_model(fallback):
            raise ConfigError(
                f"Fallback model for '{config.org_id}' is still a placeholder ('{fallback}'). "
                f"Update 'fallback_models' in orgs/{config.org_id}.yaml."
            )
