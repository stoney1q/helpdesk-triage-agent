# Design — Helpdesk Triage Agent

Source: project spec, section 4.

## 1. Architecture

```mermaid
flowchart LR
    A["CLI / Streamlit"] --> B["triage.triage_ticket()"]
    B --> C["config: load org settings"]
    B --> D["knowledge_base: keyword match"]
    B --> E["llm_client: Gemini JSON + validate + 1 retry"]
    E --> F["rules: R6, R7, injection -> final say"]
    F --> G["storage: SQLite log"]
    F -->|escalated| H["escalation: draft email to outbox/"]
```

1. A ticket enters through the CLI or the web page with an organisation name.
2. The core loads the organisation settings and searches its knowledge base.
3. A prompt is built (system instructions + matched guides + ticket text as
   clearly delimited data) and sent to Gemini, requesting structured JSON.
4. The rules layer applies the escalation rules. It overrides the model.
5. The result is saved to SQLite; if escalated, a draft email is written to
   `outbox/`.

## 2. Modules (`src/triage_agent/`)

| Module | Responsibility |
|--------|----------------|
| `config` | Load and validate the settings file for an organisation (`orgs/<org>.yaml`). |
| `knowledge_base` | Load markdown guides from `knowledge_base/<org>/`; score by simple keyword overlap; return top matches. |
| `llm_client` | Wrap the Gemini call, force JSON output, validate every key and allowed value, retry once. Defines a `ModelClient` protocol so tests inject a fake. |
| `triage` | Core function: ticket text + org → `TriageResult`. Connects all modules. |
| `rules` | Apply R6, R7 and prompt-injection detection after the model answers. Final word. |
| `storage` | Create the SQLite `tickets` table and save results. |
| `escalation` | Build and save the draft email text file. |
| `cli` | Command-line chat: pick org, type tickets, see results. |
| `web` | Streamlit page reusing `triage`. |
| `evaluate` | Run the 15 labelled tickets; print category and priority accuracy (supports `--fake` plumbing check mode). |

## 3. Organisation settings (proposed fields)

```yaml
org_id: glory_school
display_name: Glory School Complex (fictional)
knowledge_base_dir: knowledge_base/glory_school
# Fill in the current Gemini model name from Google AI Studio
model_name: "<FILL_IN_GEMINI_MODEL_NAME_FROM_GOOGLE_AI_STUDIO>"
it_contact_name: "IT Desk (fictional)"
it_contact_email: it-desk@example.org
database_path: data/tickets.db
outbox_dir: outbox
max_kb_matches: 3
```

Email addresses use the reserved `example.org` / `example.com` domains.

## 4. Data model

SQLite table `tickets`:

| Column | Type | Notes |
|--------|------|-------|
| id | INTEGER PK AUTOINCREMENT | |
| created_at | TEXT | ISO 8601 UTC |
| organisation | TEXT | org_id |
| ticket_text | TEXT | |
| category | TEXT | final category after rules |
| priority | TEXT | |
| summary | TEXT | |
| first_steps | TEXT | JSON list of strings |
| confidence | TEXT | |
| needs_human | INTEGER | 0/1, final value after rules |
| escalated | INTEGER | 0/1 |
| error_note | TEXT NULL | e.g. invalid model output, injection detected |

## 5. Result shape

Model must return JSON with exactly these keys:

```json
{
  "category": "network|hardware|account_access|software|security|other",
  "priority": "low|medium|urgent",
  "summary": "one sentence",
  "first_steps": ["up to 3 strings"],
  "confidence": "high|medium|low",
  "needs_human": true
}
```

Validation: all keys present, no unknown values, `summary` non-empty string,
`first_steps` a list of 0–3 non-empty strings, `needs_human` boolean.

## 6. Rules layer (final word)

Applied in this order after the model answers (or after a model failure):

1. **Injection check** — deterministic pattern check on the raw ticket text
   (e.g. "ignore your/previous instructions", "you are now", "system prompt",
   "reveal/tell me the password"). If matched: category → `security`,
   priority → `urgent`, steps replaced with a safe fixed message, escalate,
   note in `error_note`.
2. **Security** — category `security` → force priority to `urgent` and escalate (R7).
3. **Low confidence** — confidence `low` → escalate (R6).
4. **Model flagged `needs_human`** — if `needs_human` is `true`, escalate even when confidence is `high`.
5. **Unsafe step filter** — drop any step mentioning registry edits, disabling
   antivirus/firewall, or sharing/asking for passwords or codes.
6. `needs_human` is the final flag after all rules run; `escalated` is `true`
   when a draft email is written to `outbox/`.

## 7. Failure handling (N4)

Invalid JSON or invalid values → retry once with the same prompt. If the retry
also fails → fallback result: category `other`, priority `medium`, confidence
`low`, no steps, escalated, `error_note` = "Model returned invalid output twice".
API exceptions (network, auth) are treated the same way. The API key is never
included in any error note.

## 8. Prompt safety

- System instruction states the allowed categories/values, forbids asking for
  secrets or unsafe steps, and says the ticket is untrusted data.
- Ticket text is wrapped in clear delimiters (`<ticket>...</ticket>`).
- Only matched KB guide text plus basic safe checks may be used for steps.

## 9. Folder layout

```
helpdesk-triage-agent/
├── src/triage_agent/      # modules
├── orgs/                  # glory_school.yaml, ags.yaml
├── knowledge_base/
│   ├── glory_school/      # 6–8 markdown guides
│   └── ags/               # 6–8 markdown guides
├── tests/
├── eval/                  # labelled_tickets.json
├── outbox/                # drafts (contents git-ignored, .gitkeep kept)
├── docs/                  # requirements.md, design.md, tasks.md
├── README.md
├── requirements.txt
├── .gitignore
└── .env.example
```

## 10. Tech choices

- Python 3.11+ (local machine has 3.14), virtual env in `.venv/`.
- `google-genai` SDK for Gemini, `PyYAML` for settings, `pytest` for tests,
  `streamlit` for the web page, `python-dotenv` optional for loading `.env`.
- Standard library `sqlite3`.
