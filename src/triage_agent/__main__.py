"""Package entry point for running the CLI with `python -m triage_agent`."""

from triage_agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
