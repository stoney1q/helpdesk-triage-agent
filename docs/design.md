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
| `web_logic` | Non-UI logic for the Streamlit page (formatting, history rows, demo matching, session counting, mode handling). |
| `web` | Streamlit page reusing `triage`, `web_logic`, `rules`, `knowledge_base`, `storage`, and `escalation`. |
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

SQLite table `tickets` (`PRAGMA user_version = 1`):

| Column | Type | Notes |
|--------|------|-------|
| id | INTEGER PK AUTOINCREMENT | |
| created_at | TEXT NOT NULL | ISO 8601 UTC |
| organisation | TEXT NOT NULL | `org_id` |
| ticket_text | TEXT NOT NULL | stored verbatim |
| category | TEXT NOT NULL | final category after rules |
| priority | TEXT NOT NULL | final priority after rules |
| summary | TEXT NOT NULL | |
| first_steps | TEXT NOT NULL | JSON list of strings |
| confidence | TEXT NOT NULL | |
| needs_human | INTEGER NOT NULL | `0`/`1`, final flag after rules |
| escalated | INTEGER NOT NULL DEFAULT 0 | `0`/`1`, set when draft written |
| escalation_file | TEXT NULL | path relative to project root with forward slashes (or filename if outside root) |
| error_note | TEXT NULL | e.g. invalid output, rate limit, injection |
| model_used | TEXT NULL | model name that produced output |
| injection_detected | INTEGER NOT NULL | `0`/`1` |
| rule_notes | TEXT NOT NULL | JSON list of rule note strings |

Sample escalated row:

```text
StoredTicket(
    id=1,
    created_at='2026-12-20T00:19:01.162027+00:00',
    organisation='glory_school',
    ticket_text='I clicked a link in an email saying I won a prize and now my screen keeps flashing.',
    category='security',
    priority='urgent',
    summary='Suspicious email link clicked on lab PC.',
    first_steps=('Stop using the device.', 'Wait for IT.'),
    confidence='high',
    needs_human=True,
    escalated=True,
    escalation_file='outbox/ticket-000001-glory_school.txt',
    error_note=None,
    model_used='gemini-3.8-flash',
    injection_detected=False,
    rule_notes=('security_forced_urgent_and_escalated',)
)
```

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

Pre-screen (before calling the model, saving quota):

- `screen_ticket(ticket_text)` normalises input (Unicode NFKC, lowercase, strips
  zero-width/control characters, collapses whitespace) and checks
  `INJECTION_PATTERNS`. If detected, `build_injection_result()` returns a fixed
  `security` / `urgent` / `needs_human=True` result containing **no** ticket text.

Post-model rules applied in this fixed order by `apply_rules(model_result, ticket_text)`:

1. **Injection check** — re-run `screen_ticket()` on the raw ticket text. If
   detected, return `build_injection_result()` regardless of what the model said.
2. **Security** — category `security` → force `priority` to `urgent` and
   `needs_human` to `true` (R7).
3. **Low confidence** — confidence `low` → `needs_human` `true` (R6).
4. **Model flagged `needs_human`** — if the model set `needs_human` to `true`,
   keep it `true` even when confidence is `high`.
5. **Unsafe step filter** — remove any `first_steps` entry advising registry
   edits, disabling antivirus/firewall/security tools, sharing/entering passwords,
   PINs, OTPs or verification codes, downloading cleanup/repair/remote-access
   tools, or running commands as administrator. If any step was removed, set
   `needs_human` to `true` and add a rule note. If no steps remain after removal,
   replace them with `"Contact the IT helpdesk for help with this issue."`

Monotonicity: rules may only make results more cautious. They never lower
priority, never change `needs_human` from `true` to `false`, and never remove
an escalation.

When the model fails (`ModelOutputError`, `RateLimitError`, or
`ModelUnavailableError`), `fallback_result(error_note)` returns `category="other"`,
`priority="medium"`, `confidence="low"`, `needs_human=True`, an IT-notified first
step, and the error note (rate-limit note states the daily model limit was
reached).

`escalated` is recorded as `true` when a draft email is written to `outbox/`.

## 7. Failure handling (N4)

| Failure | Behaviour | Error / Escalation |
|---------|-----------|--------------------|
| Invalid JSON or invalid fields | Retry once on the same model; if it fails again, stop | `ModelOutputError` → `fallback_result(INVALID_OUTPUT_ERROR_NOTE)` |
| HTTP 429 / quota exhausted | Do not retry same model, do not wait; move to next model in order | `RateLimitError` (if all exhausted → `AllModelsBusyError`) |
| Temporary overload (`500`, `503`, `504`, `UNAVAILABLE`, `INTERNAL`, `DEADLINE_EXCEEDED`) | Do not retry same model, do not wait; move to next model in order | `ModelOverloadedError` (if all busy → `AllModelsBusyError`) |
| All models rate limited or overloaded | Escalate with busy note listing rate-limited and overloaded models | `AllModelsBusyError` → `fallback_result(ALL_MODELS_BUSY_ERROR_NOTE)` |
| Auth / config / request errors (`400`, `401`, `403`, `404`, missing key) or network errors | Do not retry, do not fall back (so mistakes are not hidden) | `ModelUnavailableError` / `ConfigError` → `fallback_result(MODEL_UNAVAILABLE_ERROR_NOTE)` |

The API key is never included in any error message or error note. All fallback
results use `category="other"`, `priority="medium"`, `confidence="low"`,
`needs_human=True`, and an IT-notified first step.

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

## 10. Web page (`src/triage_agent/web.py` and `web_logic.py`)

- **Theme pinning (`.streamlit/config.toml`)**: locks `base = "light"` with explicit neutral `primaryColor`, `backgroundColor`, `secondaryBackgroundColor`, `textColor`, `linkColor`, `borderColor`, and dataframe header colours, plus `[browser] gatherUsageStats = false`. This stops a browser dark-mode preference from painting near-white text onto light surfaces and configures Streamlit's canvas dataframe header colours directly.
- **Separation of concerns**: all non-drawing logic (outcome formatting, pipeline step trail, history row building, demo case loading/matching, session request counting, sidebar tint derivation, contrast verification table, and mode handling) lives in `src/triage_agent/web_logic.py` as plain functions tested without Streamlit. `src/triage_agent/web.py` only draws widgets and delegates to `web_logic`.
- **Modes**:
  - **Demo** (default): shows clickable sample cards in a two-column grid (label + category tag from `demo/demo_cases.json`, 4 per organisation) plus a `"Type your own ticket"` button. Clicking a card runs that sample once via `on_click` callback (no double submit) through the real `triage_ticket()` using `FakeModelClient` in a session-scoped temporary database and outbox folder. Never touches `data/` or `outbox/`.
  - **Dry run**: no sample cards; runs only `screen_ticket()` and knowledge base matching with no model call, no database, and no outbox.
  - **Live**: no sample cards; lazily creates and caches `GeminiClient` in session state so throttling persists, requires ticking a one-time free-tier quota acknowledgement before the first request, tracks per-model session request counts (warning at 10+), and uses the real `data/tickets.db` and `outbox/`.
- **Empty state & result feedback**:
  - When no result is displayed for the active mode, three constant safety chips appear above the form: *"Security tickets always go to a human"*, *"Ticket text is treated as data, never as instructions"*, and *"Nothing is ever emailed"*.
  - Each triage result shows a 4-chip step trail derived from the real outcome (`Screened`, `Classified`, `Rules applied`, `Escalated` or `Resolved`), each with an explicit status word rather than colour alone (for example `Classified: skipped` on prompt-injection tickets).
- **Safe rendering**: ticket text, model output, and draft previews are rendered strictly with plain-text widgets (`st.text`, `st.code`, `st.badge`, `st.caption`) — never HTML or markdown. API keys and environment values are never displayed or logged.
- **Per-organisation branding (polish)**: each org YAML defines a validated `branding:` block (`primary_color`, `accent_color`, `background_color`, `text_color` as `#RRGGBB`, `tagline`, and `logo_path` inside `assets/`). Original SVG badges live in `assets/logos/` (graduation cap for `glory_school`, rocket for `ags`; plain shapes only, no text or external references). `build_brand_css()`, `derive_sidebar_tint()`, `load_logo_svg()`, and `build_brand_html()` in `web_logic.py` feed the single `unsafe_allow_html=True` call in `web.py` (CSS + header + 72px SVG logo + `"FICTIONAL DEMO"` pill + single-line fluid title with `"(Fictional)"` moved into the pill + tagline + bottom accent stripe). The CSS explicitly styles tabs, radio buttons, checkboxes, selectbox, text area & placeholder, labels, captions, expander, alerts, `st.badge`, dataframe container/header, focus rings, links, sidebar tint, buttons, step chips, and footer (with `opacity: 1`). Every selector group is documented with comments because Streamlit DOM internals can change between releases. No ticket text, model output, or user input ever enters CSS or HTML, and no external fonts or images are used. `build_contrast_table()` checks every foreground/background pair for both organisations and `.streamlit/config.toml` against ≥ 4.5:1 for normal text and ≥ 3:1 for large text and UI borders. `@media (max-width: 640px)` stacks the header and shrinks the logo to 44px on phone widths.

## 11. Tech choices

- Python 3.11+ (local machine has 3.14), virtual env in `.venv/`.
- `google-genai` SDK for Gemini, `PyYAML` for settings, `pytest` for tests,
  `streamlit` for the web page, `python-dotenv` optional for loading `.env`.
- Standard library `sqlite3`.
