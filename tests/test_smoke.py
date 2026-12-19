"""Smoke tests verifying project setup and package import."""

import triage_agent


def test_package_imports() -> None:
    """Confirm the triage_agent package imports and exposes a version string."""
    assert isinstance(triage_agent.__version__, str)
    assert triage_agent.__version__
