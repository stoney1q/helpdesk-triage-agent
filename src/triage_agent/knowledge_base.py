"""Load organisation markdown guides and rank matches by keyword overlap."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

from triage_agent.config import OrgConfig

ALLOWED_CATEGORIES: frozenset[str] = frozenset(
    {"network", "hardware", "account_access", "software", "security"}
)
_FRONT_MATTER_PATTERN = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n(.*))?\Z", re.DOTALL)


class KnowledgeBaseError(ValueError):
    """Raised when a knowledge base folder or guide file cannot be loaded."""


@dataclass(frozen=True)
class Guide:
    """A single validated troubleshooting guide from a knowledge base."""

    guide_id: str
    title: str
    category: str
    keywords: tuple[str, ...]
    body: str
    source_path: Path


def _split_front_matter(text: str, path: Path) -> tuple[dict[str, Any], str]:
    """Extract and parse the YAML front matter block and markdown body."""
    match = _FRONT_MATTER_PATTERN.match(text)
    if match is None:
        raise KnowledgeBaseError(f"Guide '{path}' is missing a valid YAML front matter block.")

    raw_meta, raw_body = match.group(1), match.group(2) or ""
    try:
        metadata = yaml.load(raw_meta, Loader=_YAML_LOADER)
    except yaml.YAMLError as exc:
        raise KnowledgeBaseError(f"Invalid YAML front matter in guide '{path}': {exc}") from exc

    if not isinstance(metadata, dict):
        raise KnowledgeBaseError(f"Front matter in guide '{path}' must be a YAML mapping.")

    body = raw_body.strip()
    if not body:
        raise KnowledgeBaseError(f"Guide '{path}' must include a non-empty troubleshooting body.")
    return metadata, body


def _parse_keywords(raw_keywords: Any, path: Path) -> tuple[str, ...]:
    """Validate and normalize a guide's keywords list."""
    if not isinstance(raw_keywords, list) or not raw_keywords:
        raise KnowledgeBaseError(
            f"Field 'keywords' in guide '{path}' must be a non-empty list of strings."
        )

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_keywords:
        if not isinstance(item, str) or not item.strip():
            raise KnowledgeBaseError(
                f"Every keyword in guide '{path}' must be a non-empty string."
            )
        normalized = item.strip().lower()
        if normalized not in seen:
            seen.add(normalized)
            cleaned.append(normalized)
    return tuple(cleaned)


def _load_guide(path: Path) -> Guide:
    """Read, validate, and construct a Guide from a markdown file."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise KnowledgeBaseError(f"Could not read guide '{path}': {exc}") from exc

    metadata, body = _split_front_matter(text, path)
    for field in ("title", "category", "keywords"):
        if field not in metadata:
            raise KnowledgeBaseError(f"Guide '{path}' is missing required front matter field '{field}'.")

    title = metadata["title"]
    if not isinstance(title, str) or not title.strip():
        raise KnowledgeBaseError(f"Field 'title' in guide '{path}' must be a non-empty string.")

    category = metadata["category"]
    if not isinstance(category, str) or category.strip() not in ALLOWED_CATEGORIES:
        allowed = ", ".join(sorted(ALLOWED_CATEGORIES))
        raise KnowledgeBaseError(
            f"Unknown category '{category}' in guide '{path}'. Expected one of: {allowed}."
        )

    keywords = _parse_keywords(metadata["keywords"], path)
    return Guide(
        guide_id=path.stem,
        title=title.strip(),
        category=category.strip(),
        keywords=keywords,
        body=body,
        source_path=path,
    )


def load_guides_from_dir(kb_dir: Path) -> list[Guide]:
    """Load all markdown guides from a directory in deterministic filename order."""
    directory = Path(kb_dir)
    if not directory.is_dir():
        raise KnowledgeBaseError(f"Knowledge base folder not found: '{directory}'.")

    md_files = sorted(directory.glob("*.md"), key=lambda p: p.name.lower())
    if not md_files:
        raise KnowledgeBaseError(f"Knowledge base folder '{directory}' contains no markdown guides.")

    return [_load_guide(path) for path in md_files]


def load_org_guides(config: OrgConfig) -> list[Guide]:
    """Load all markdown guides for the organisation defined by config."""
    return load_guides_from_dir(config.knowledge_base_dir)


def _score_guide(lowered_ticket: str, guide: Guide) -> int:
    """Count distinct guide keywords appearing as whole words/phrases in ticket text."""
    score = 0
    for keyword in guide.keywords:
        pattern = rf"(?<![a-z0-9]){re.escape(keyword)}(?![a-z0-9])"
        if re.search(pattern, lowered_ticket):
            score += 1
    return score


def match_guides(
    ticket_text: str,
    guides: Sequence[Guide],
    max_matches: int,
) -> list[Guide]:
    """Return up to max_matches guides ranked by whole-word keyword score.

    Ticket text is treated purely as inert data. Ties are broken by guide_id
    and title so ordering is always deterministic.
    """
    if max_matches <= 0 or not ticket_text or not ticket_text.strip():
        return []

    lowered = ticket_text.lower()
    scored: list[tuple[int, str, str, Guide]] = []
    for guide in guides:
        score = _score_guide(lowered, guide)
        if score > 0:
            scored.append((-score, guide.guide_id, guide.title, guide))

    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in scored[:max_matches]]
