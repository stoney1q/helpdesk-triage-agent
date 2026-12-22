# Tasks — Helpdesk Triage Agent

Build strictly in order. Finish and test each task, show results, wait for
approval, then commit to git before the next one.

| # | Task | Done when | Status |
|---|------|-----------|--------|
| 0 | Docs: requirements, design, tasks | Files reviewed and approved | Done |
| 1 | Project setup: folder layout, `.venv`, `requirements.txt`, `.gitignore` (excludes `.env`, DB, outbox contents, venv), `.env.example` placeholder, `git init` | Layout exists, venv installs, `pytest` runs | Done |
| 2 | Config module + `orgs/glory_school.yaml`, `orgs/ags.yaml` (model name as a setting) | Unit tests pass | Done |
| 3 | Knowledge base: 6–8 fictional guides per org, loader, keyword matcher | Unit tests pass | Done |
| 4 | LLM client: Gemini JSON call, full validation, one retry, fallback models, throttle, fake model for tests | Unit tests pass, no real API calls | Done |
| 5 | Rules layer: low confidence, security, injection → security, unsafe step filter, fallback result | Unit tests pass | Done |
| 6 | Storage: SQLite table + save function | Unit tests pass (temp DB) | Done |
| 7 | Escalation: draft email builder writing to outbox | Unit tests pass (temp dir) | Done |
| 8 | Triage core: connect all modules into one function | Unit tests pass with fake model | Done |
| 9 | CLI chat: pick org, type tickets, see results | Manual run + tests | Done |
| 10 | Evaluation script + 15 labelled tickets | Prints category and priority accuracy | Done |
| 11 | Streamlit page reusing triage core | Page runs locally | Done |
| — | Polish: per-org branding, SVG logos, responsive layout, contrast & security tests | Unit + AppTest pass | Done |
| 12 | README: setup, design, eval results, known limits, security note | Reviewed | Pending |

## Working rules

- Tests never call the real Gemini API.
- API key only from `GEMINI_API_KEY`; never printed, logged or committed.
- No real names, Wi-Fi names, passwords or company data.
- Nothing is emailed; drafts are text files in `outbox/`.
- Stop and ask if something is unclear or conflicting.
