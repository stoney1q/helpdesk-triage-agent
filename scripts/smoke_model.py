"""Manual smoke test for the real Gemini model client.

WARNING: Running this script sends ONE real request to Gemini, which uses
1 of your 20 daily free-tier requests on the selected model. Do not run it
inside pytest or automated loops.

Run from the repository root with:
    .\\.venv\\Scripts\\python.exe scripts\\smoke_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from triage_agent.config import load_org_config, validate_model_name
from triage_agent.knowledge_base import load_org_guides, match_guides
from triage_agent.llm_client import GeminiClient, build_prompt, call_model_with_fallback


def main() -> None:
    """Send one harmless ticket to Gemini and print the validated result."""
    config = load_org_config("glory_school")
    validate_model_name(config)

    guides = load_org_guides(config)
    ticket_text = "The projector in Room 2 is not showing my laptop display."
    matched = match_guides(ticket_text, guides, config.max_kb_matches)
    prompt = build_prompt(config, matched, ticket_text)

    client = GeminiClient()
    response = call_model_with_fallback(client, prompt, config)

    print(f"Model used: {response.model_name}")
    print("Attempts:")
    for attempt in response.attempts:
        print(f"  - {attempt.model_name}: {attempt.outcome}")
    print(f"Result: {response.result}")


if __name__ == "__main__":
    main()
