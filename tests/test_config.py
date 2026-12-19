"""Unit tests for the organisation configuration loader."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from triage_agent.config import (
    MODEL_NAME_PLACEHOLDER,
    ConfigError,
    OrgConfig,
    load_org_config,
    validate_model_name,
)


def _valid_org_payload(org_id: str = "glory_school") -> dict[str, object]:
    """Return a minimal valid configuration mapping for temporary YAML tests."""
    return {
        "org_id": org_id,
        "display_name": "Example Org (Fictional)",
        "knowledge_base_dir": f"knowledge_base/{org_id}",
        "model_name": "gemini-3.8-flash",
        "fallback_models": ["gemini-helium", "gemini-4-hydrogen"],
        "it_contact_name": "Example IT Desk (Fictional)",
        "it_contact_email": "it-desk@example.org",
        "database_path": "data/tickets.db",
        "outbox_dir": "outbox",
        "max_kb_matches": 3,
    }


def _write_yaml(path: Path, payload: object) -> None:
    """Write a YAML document to a temporary file."""
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")


@pytest.mark.parametrize(
    ("org_id", "expected_kb", "expected_email_domain"),
    [
        ("glory_school", Path("knowledge_base/glory_school"), "@example.org"),
        ("ags", Path("knowledge_base/ags"), "@example.com"),
    ],
)
def test_load_real_organisations(
    org_id: str, expected_kb: Path, expected_email_domain: str
) -> None:
    """Both bundled fictional org configs load cleanly with primary and fallback models."""
    cfg = load_org_config(org_id)

    assert isinstance(cfg, OrgConfig)
    assert cfg.org_id == org_id
    assert cfg.knowledge_base_dir == expected_kb
    assert cfg.it_contact_email.endswith(expected_email_domain)
    assert cfg.model_name == "gemini-3.8-flash"
    assert cfg.fallback_models == ("gemini-helium", "gemini-4-hydrogen")
    assert cfg.database_path == Path("data/tickets.db")
    assert cfg.outbox_dir == Path("outbox")
    assert cfg.max_kb_matches == 3


@pytest.mark.parametrize("bad_name", ["unknown_org", "", "../glory_school"])
def test_unknown_organisation_raises(bad_name: str) -> None:
    """Unsupported or unsafe organisation names raise a clear ConfigError."""
    with pytest.raises(ConfigError, match="Unknown organisation"):
        load_org_config(bad_name)


def test_missing_file_raises(tmp_path: Path) -> None:
    """A supported organisation missing its YAML file raises a clear ConfigError."""
    with pytest.raises(ConfigError, match="not found"):
        load_org_config("glory_school", orgs_dir=tmp_path)


def test_invalid_yaml_raises(tmp_path: Path) -> None:
    """Malformed YAML raises a clear ConfigError."""
    broken_file = tmp_path / "glory_school.yaml"
    broken_file.write_text("org_id: glory_school\nmodel_name: [unterminated\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_org_config("glory_school", orgs_dir=tmp_path)


def test_non_mapping_yaml_raises(tmp_path: Path) -> None:
    """Top-level YAML that is not a mapping raises ConfigError."""
    _write_yaml(tmp_path / "ags.yaml", ["not", "a", "mapping"])

    with pytest.raises(ConfigError, match="mapping"):
        load_org_config("ags", orgs_dir=tmp_path)


@pytest.mark.parametrize(
    "missing_field",
    [
        "org_id",
        "display_name",
        "knowledge_base_dir",
        "model_name",
        "fallback_models",
        "it_contact_name",
        "it_contact_email",
        "database_path",
        "outbox_dir",
        "max_kb_matches",
    ],
)
def test_missing_required_field_raises(tmp_path: Path, missing_field: str) -> None:
    """Omitting any required field raises a ConfigError naming that field."""
    payload = _valid_org_payload("glory_school")
    del payload[missing_field]
    _write_yaml(tmp_path / "glory_school.yaml", payload)

    with pytest.raises(ConfigError, match=missing_field):
        load_org_config("glory_school", orgs_dir=tmp_path)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("display_name", 123),
        ("it_contact_email", "   "),
        ("max_kb_matches", "three"),
        ("max_kb_matches", True),
        ("max_kb_matches", 0),
        ("max_kb_matches", -2),
        ("fallback_models", "gemini-helium"),
        ("fallback_models", 123),
        ("fallback_models", [""]),
        ("fallback_models", ["   "]),
        ("fallback_models", [123]),
    ],
)
def test_wrong_field_type_or_value_raises(
    tmp_path: Path, field: str, bad_value: object
) -> None:
    """Wrong field types or invalid values raise a clear ConfigError."""
    payload = _valid_org_payload("ags")
    payload[field] = bad_value
    _write_yaml(tmp_path / "ags.yaml", payload)

    with pytest.raises(ConfigError, match=field):
        load_org_config("ags", orgs_dir=tmp_path)


def test_mismatched_org_id_raises(tmp_path: Path) -> None:
    """An org_id that disagrees with the requested organisation name raises ConfigError."""
    payload = _valid_org_payload("ags")
    _write_yaml(tmp_path / "glory_school.yaml", payload)

    with pytest.raises(ConfigError, match="does not match"):
        load_org_config("glory_school", orgs_dir=tmp_path)


@pytest.mark.parametrize(
    "placeholder_value",
    [MODEL_NAME_PLACEHOLDER, "REPLACE_WITH_ANYTHING", "   "],
)
def test_validate_model_name_rejects_placeholder(
    tmp_path: Path, placeholder_value: str
) -> None:
    """validate_model_name rejects the placeholder or blank values."""
    payload = _valid_org_payload("glory_school")
    payload["model_name"] = placeholder_value
    _write_yaml(tmp_path / "glory_school.yaml", payload)

    if placeholder_value.strip():
        cfg = load_org_config("glory_school", orgs_dir=tmp_path)
    else:
        cfg = load_org_config("glory_school")
        cfg = OrgConfig(**{**cfg.__dict__, "model_name": placeholder_value})

    with pytest.raises(ConfigError, match="placeholder"):
        validate_model_name(cfg)


def test_empty_fallback_models_allowed(tmp_path: Path) -> None:
    """An empty fallback_models list is valid when no fallbacks are configured."""
    payload = _valid_org_payload("ags")
    payload["fallback_models"] = []
    _write_yaml(tmp_path / "ags.yaml", payload)

    cfg = load_org_config("ags", orgs_dir=tmp_path)
    assert cfg.fallback_models == ()


def test_validate_model_name_rejects_placeholder_fallback(tmp_path: Path) -> None:
    """validate_model_name also rejects placeholder values inside fallback_models."""
    payload = _valid_org_payload("glory_school")
    payload["fallback_models"] = [MODEL_NAME_PLACEHOLDER]
    _write_yaml(tmp_path / "glory_school.yaml", payload)

    cfg = load_org_config("glory_school", orgs_dir=tmp_path)
    with pytest.raises(ConfigError, match="placeholder"):
        validate_model_name(cfg)


def test_validate_model_name_accepts_real_name(tmp_path: Path) -> None:
    """validate_model_name passes once a non-placeholder model name is set."""
    payload = _valid_org_payload("ags")
    payload["model_name"] = "example-gemini-model-name"
    _write_yaml(tmp_path / "ags.yaml", payload)

    cfg = load_org_config("ags", orgs_dir=tmp_path)
    validate_model_name(cfg)
