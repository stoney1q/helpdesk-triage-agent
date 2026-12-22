"""Unit tests for the organisation configuration loader."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from triage_agent.config import (
    MODEL_NAME_PLACEHOLDER,
    ConfigError,
    OrgBranding,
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
        "branding": {
            "primary_color": "#16325C",
            "accent_color": "#D4A017",
            "background_color": "#F5F7FA",
            "text_color": "#1A2433",
            "tagline": "Fictional helpdesk demo tagline",
            "logo_path": f"assets/logos/{org_id}.svg",
        },
    }


def _create_fake_assets(tmp_path: Path, org_id: str = "glory_school") -> Path:
    """Create a minimal temporary assets/logos/<org_id>.svg and return assets_dir."""
    assets_dir = tmp_path / "assets"
    logo_dir = assets_dir / "logos"
    logo_dir.mkdir(parents=True, exist_ok=True)
    (logo_dir / f"{org_id}.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"></svg>',
        encoding="utf-8",
    )
    return assets_dir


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
    assert isinstance(cfg.branding, OrgBranding)
    assert cfg.branding.primary_color.startswith("#")
    assert cfg.branding.accent_color.startswith("#")
    assert cfg.branding.background_color.startswith("#")
    assert cfg.branding.text_color.startswith("#")
    assert cfg.branding.tagline
    assert cfg.branding.logo_path == Path(f"assets/logos/{org_id}.svg")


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
        "branding",
    ],
)
def test_missing_required_field_raises(tmp_path: Path, missing_field: str) -> None:
    """Omitting any required field raises a ConfigError naming that field."""
    assets_dir = _create_fake_assets(tmp_path, "glory_school")
    payload = _valid_org_payload("glory_school")
    del payload[missing_field]
    _write_yaml(tmp_path / "glory_school.yaml", payload)

    with pytest.raises(ConfigError, match=missing_field):
        load_org_config("glory_school", orgs_dir=tmp_path, assets_dir=assets_dir)


@pytest.mark.parametrize(
    "missing_branding_field",
    [
        "primary_color",
        "accent_color",
        "background_color",
        "text_color",
        "tagline",
        "logo_path",
    ],
)
def test_missing_branding_subfield_raises(tmp_path: Path, missing_branding_field: str) -> None:
    """Omitting any required branding field raises a clear ConfigError."""
    assets_dir = _create_fake_assets(tmp_path, "glory_school")
    payload = _valid_org_payload("glory_school")
    branding = dict(payload["branding"])  # type: ignore[arg-type]
    del branding[missing_branding_field]
    payload["branding"] = branding
    _write_yaml(tmp_path / "glory_school.yaml", payload)

    with pytest.raises(ConfigError, match=f"branding.{missing_branding_field}"):
        load_org_config("glory_school", orgs_dir=tmp_path, assets_dir=assets_dir)


@pytest.mark.parametrize(
    "bad_hex",
    ["blue", "#12345", "#1234567", "#GGGGGG", "16325C", 123456, ""],
)
def test_invalid_branding_hex_color_raises(tmp_path: Path, bad_hex: object) -> None:
    """Invalid hex colours raise a clear ConfigError naming the field."""
    assets_dir = _create_fake_assets(tmp_path, "ags")
    payload = _valid_org_payload("ags")
    branding = dict(payload["branding"])  # type: ignore[arg-type]
    branding["primary_color"] = bad_hex
    payload["branding"] = branding
    _write_yaml(tmp_path / "ags.yaml", payload)

    with pytest.raises(ConfigError, match="branding.primary_color"):
        load_org_config("ags", orgs_dir=tmp_path, assets_dir=assets_dir)


def test_branding_not_mapping_raises(tmp_path: Path) -> None:
    """A non-mapping branding section raises ConfigError."""
    assets_dir = _create_fake_assets(tmp_path, "ags")
    payload = _valid_org_payload("ags")
    payload["branding"] = "not-a-mapping"
    _write_yaml(tmp_path / "ags.yaml", payload)

    with pytest.raises(ConfigError, match="branding"):
        load_org_config("ags", orgs_dir=tmp_path, assets_dir=assets_dir)


def test_missing_logo_file_raises(tmp_path: Path) -> None:
    """A branding logo_path pointing to a non-existent file raises ConfigError."""
    assets_dir = _create_fake_assets(tmp_path, "glory_school")
    payload = _valid_org_payload("glory_school")
    branding = dict(payload["branding"])  # type: ignore[arg-type]
    branding["logo_path"] = "assets/logos/does_not_exist.svg"
    payload["branding"] = branding
    _write_yaml(tmp_path / "glory_school.yaml", payload)

    with pytest.raises(ConfigError, match="not found"):
        load_org_config("glory_school", orgs_dir=tmp_path, assets_dir=assets_dir)


@pytest.mark.parametrize(
    "bad_logo_path",
    ["../outside.svg", "orgs/glory_school.yaml", "assets/../outside.svg"],
)
def test_logo_path_outside_assets_raises(tmp_path: Path, bad_logo_path: str) -> None:
    """A logo_path escaping assets/ raises ConfigError."""
    assets_dir = _create_fake_assets(tmp_path, "glory_school")
    (tmp_path / "orgs").mkdir(exist_ok=True)
    (tmp_path / "orgs" / "glory_school.yaml").write_text("dummy", encoding="utf-8")
    payload = _valid_org_payload("glory_school")
    branding = dict(payload["branding"])  # type: ignore[arg-type]
    branding["logo_path"] = bad_logo_path
    payload["branding"] = branding
    _write_yaml(tmp_path / "glory_school.yaml", payload)

    with pytest.raises(ConfigError, match="assets"):
        load_org_config("glory_school", orgs_dir=tmp_path, assets_dir=assets_dir)


def test_absolute_logo_path_raises(tmp_path: Path) -> None:
    """An absolute logo_path is rejected with ConfigError."""
    assets_dir = _create_fake_assets(tmp_path, "ags")
    payload = _valid_org_payload("ags")
    branding = dict(payload["branding"])  # type: ignore[arg-type]
    branding["logo_path"] = str((assets_dir / "logos" / "ags.svg").resolve())
    payload["branding"] = branding
    _write_yaml(tmp_path / "ags.yaml", payload)

    with pytest.raises(ConfigError, match="relative path"):
        load_org_config("ags", orgs_dir=tmp_path, assets_dir=assets_dir)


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
    assets_dir = _create_fake_assets(tmp_path, "ags")
    payload = _valid_org_payload("ags")
    payload[field] = bad_value
    _write_yaml(tmp_path / "ags.yaml", payload)

    with pytest.raises(ConfigError, match=field):
        load_org_config("ags", orgs_dir=tmp_path, assets_dir=assets_dir)


def test_mismatched_org_id_raises(tmp_path: Path) -> None:
    """An org_id that disagrees with the requested organisation name raises ConfigError."""
    assets_dir = _create_fake_assets(tmp_path, "ags")
    payload = _valid_org_payload("ags")
    _write_yaml(tmp_path / "glory_school.yaml", payload)

    with pytest.raises(ConfigError, match="does not match"):
        load_org_config("glory_school", orgs_dir=tmp_path, assets_dir=assets_dir)


@pytest.mark.parametrize(
    "placeholder_value",
    [MODEL_NAME_PLACEHOLDER, "REPLACE_WITH_ANYTHING", "   "],
)
def test_validate_model_name_rejects_placeholder(
    tmp_path: Path, placeholder_value: str
) -> None:
    """validate_model_name rejects the placeholder or blank values."""
    assets_dir = _create_fake_assets(tmp_path, "glory_school")
    payload = _valid_org_payload("glory_school")
    payload["model_name"] = placeholder_value
    _write_yaml(tmp_path / "glory_school.yaml", payload)

    if placeholder_value.strip():
        cfg = load_org_config("glory_school", orgs_dir=tmp_path, assets_dir=assets_dir)
    else:
        cfg = load_org_config("glory_school")
        cfg = OrgConfig(**{**cfg.__dict__, "model_name": placeholder_value})

    with pytest.raises(ConfigError, match="placeholder"):
        validate_model_name(cfg)


def test_empty_fallback_models_allowed(tmp_path: Path) -> None:
    """An empty fallback_models list is valid when no fallbacks are configured."""
    assets_dir = _create_fake_assets(tmp_path, "ags")
    payload = _valid_org_payload("ags")
    payload["fallback_models"] = []
    _write_yaml(tmp_path / "ags.yaml", payload)

    cfg = load_org_config("ags", orgs_dir=tmp_path, assets_dir=assets_dir)
    assert cfg.fallback_models == ()


def test_validate_model_name_rejects_placeholder_fallback(tmp_path: Path) -> None:
    """validate_model_name also rejects placeholder values inside fallback_models."""
    assets_dir = _create_fake_assets(tmp_path, "glory_school")
    payload = _valid_org_payload("glory_school")
    payload["fallback_models"] = [MODEL_NAME_PLACEHOLDER]
    _write_yaml(tmp_path / "glory_school.yaml", payload)

    cfg = load_org_config("glory_school", orgs_dir=tmp_path, assets_dir=assets_dir)
    with pytest.raises(ConfigError, match="placeholder"):
        validate_model_name(cfg)


def test_validate_model_name_accepts_real_name(tmp_path: Path) -> None:
    """validate_model_name passes once a non-placeholder model name is set."""
    assets_dir = _create_fake_assets(tmp_path, "ags")
    payload = _valid_org_payload("ags")
    payload["model_name"] = "example-gemini-model-name"
    _write_yaml(tmp_path / "ags.yaml", payload)

    cfg = load_org_config("ags", orgs_dir=tmp_path, assets_dir=assets_dir)
    validate_model_name(cfg)
