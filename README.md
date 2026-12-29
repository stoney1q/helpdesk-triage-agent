# Helpdesk Triage Agent

The Helpdesk Triage Agent reads an IT support ticket, classifies its category and priority, and suggests first troubleshooting steps from a small local knowledge base. It sends security and low-confidence tickets to a human by writing a draft escalation email to a local folder; nothing is ever emailed.

## Screenshots

![Glory School Complex in Demo mode after running the unknown USB drive sample ticket, showing the security banner, step trail and result card](docs/images/glory-school-security-result.png)

Glory School Complex in Demo mode after running a sample security ticket. The result shows a security banner, a four-step trail, a priority badge and the result card.

![Association of Ghana Startups in Demo mode showing four sample ticket cards, a type-your-own-ticket button and the empty form](docs/images/ags-sample-cards.png)

Association of Ghana Startups in Demo mode. Each sample card has a category tag; the three short notes above the form are fixed text.

![Association of Ghana Startups in Dry run mode with the empty ticket form](docs/images/dry-run-mode.png)

Association of Ghana Startups in Dry run mode. This mode shows no sample cards and calls no model.

![The page at phone width in Live mode, with the free-quota notice and the acknowledgement checkbox](docs/images/phone-view.png)

The page at phone width in Live mode, before the free-quota box is ticked.

## What it does

The agent reads a support ticket, classifies its category and priority, and suggests up to three first steps based on matching guides in a small knowledge base. It escalates to a human when needed, logs every ticket in a local SQLite database, and writes a draft escalation email as a text file. The draft is never sent.

Two fictional organisations share one codebase through settings files in `orgs/`: Glory School Complex (Fictional) and Association of Ghana Startups (Fictional). All names, contacts and details are made up.

## How it works

```text
ticket text + organisation
        |
        v
input checks        clean control characters, reject empty text, truncate long text
        |
        v
injection pre-screen ---- flagged ----> fixed security/urgent result, no model call
        | clear
        v
knowledge base matching (keyword overlap, up to 3 guides)
        |
        v
prompt build -> model call with fallback chain (primary model, then fallbacks)
        |
        v
rules layer (final word over the model)
        |
        v
SQLite log -> escalation draft in outbox/ when a human is needed
```

Modules in `src/triage_agent/`:

- `config.py`: loads and validates an organisation's settings file from `orgs/`.
- `knowledge_base.py`: loads the markdown guides and ranks them by keyword overlap.
- `llm_client.py`: builds the prompt, calls Gemini, validates the JSON reply, retries once, falls back between models and throttles calls.
- `rules.py`: the injection pre-screen, the safety rules and the fallback result.
- `triage.py`: the core function that connects all the modules above.
- `storage.py`: the SQLite ticket log.
- `escalation.py`: builds and saves the draft escalation email as a text file.
- `cli.py`: the command-line chat (`__main__.py` exposes it as `python -m triage_agent`).
- `web.py` and `web_logic.py`: the Streamlit page and its non-drawing logic.

## Safety design

- The injection pre-screen runs on the full ticket text before any model call. A flagged ticket gets a fixed security, urgent result that contains no ticket text.
- Security tickets always escalate and are forced to urgent priority.
- Low-confidence results always escalate.
- The rules layer can only make a result more cautious. It never lowers a priority and never removes an escalation (see [docs/design.md](docs/design.md)).
- Ticket text is treated as data. It is placed inside `<ticket>` delimiters, any delimiter tags in it are replaced, and it is never placed in CSS or HTML on the web page.
- An unsafe-step filter removes model-suggested steps that match risky phrases, such as editing the registry or sharing a password, and escalates the ticket when it removes one.
- Nothing is ever emailed. Escalation drafts are plain text files in `outbox/`.
- The API key is read only from the `GEMINI_API_KEY` environment variable and is kept out of error messages.

The pre-screen and the step filter are pattern and keyword checks, so they can miss cleverly worded attacks and unusual phrasing. See [docs/known_limits.md](docs/known_limits.md).

## Ways to use it

**Command line chat.** `python -m triage_agent.cli` asks which organisation to use, then reads one ticket per line. The commands `/help`, `/org`, `/history` and `/quit` are available. With `--dry-run` it runs only the injection pre-screen and knowledge base matching, with no model call and nothing saved.

**Streamlit page.** The page has three modes, chosen in the sidebar:

- Demo replays scripted sample responses through the real triage pipeline, using a temporary database and outbox folder. It never calls a model.
- Dry run runs only the injection pre-screen and knowledge base matching. No model is called and nothing is saved.
- Live calls the configured Gemini models, saves tickets to `data/tickets.db` and writes escalation drafts to `outbox/`. It asks you to tick a free-quota notice before the first request.

## Quick start

These commands are for Windows PowerShell. The project requires Python 3.11 or newer (see `pyproject.toml`) and was developed on Python 3.14.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Open `.env` and replace the placeholder with your own Gemini API key. `.env` is listed in `.gitignore`, so it is not committed.

The tests are offline and need no key. The suite has 344 tests.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Run the command-line chat in dry-run mode (no key needed), then the web page:

```powershell
.\.venv\Scripts\python.exe -m triage_agent.cli --dry-run
.\.venv\Scripts\python.exe -m streamlit run src/triage_agent/web.py
```

The web page opens in Demo mode, which needs no key. Only Live mode, and the command-line chat without `--dry-run`, call the real Gemini API.

## Free-tier notes

Live mode uses the free Gemini API. The author observed limits of about 5 requests per minute and 20 requests per day per model in Google AI Studio; these limits can change. Calls to the same model are spaced at least 13 seconds apart by default, and the web page shows a per-model request count for the session with a warning at 10 requests.

Both settings files, `orgs/glory_school.yaml` and `orgs/ags.yaml`, set the same model chain: `gemini-3.8-flash` first, then `gemini-helium`, then `gemini-4-hydrogen`. A rate limit or a temporary overload moves the request to the next model. Overloads and rate limits did happen during evaluation, which is why `scripts/evaluate.py` has `--resume` and `--patience`.

## Evaluation

**Method.** There are 15 development tickets in `eval/tickets.json` and 10 held-out tickets in `eval/heldout_tickets.json`. They were drafted by an AI assistant (Claude) and accepted by the author; no second human checked the labels. The 15 development tickets and their labels were written before the priority rubric in [docs/priority_rubric.md](docs/priority_rubric.md). The 10 held-out tickets were labelled using the rubric, and the rubric was written with the AI assistant after the v1 results on the development set. Each results file in `eval/results/` records one model, `gemini-4-hydrogen`, run on its own with no fallback chain, and every results file used here is committed to the repository.

A plan for a run, which makes no model calls, can be printed with:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate.py --model gemini-4-hydrogen --tickets eval/heldout_tickets.json --label v2-heldout --plan
```

**What the tags mean.** Tag `eval-v1` marks the last commit before the prompt change. Tag `eval-v2` marks the commit that added the rubric to the prompt. The results files and the `--patience` option were committed later on main, so the tags mark prompt versions and not result commits. File names carry the date a run started, so a run that finished later keeps its start date. The v1 development results file was created before the prompt fingerprint field existed, so its prompt version is established by the git history and not by a stored fingerprint.

Each results file records the git commit id of the code that produced it. The repository history was rewritten once afterwards to change the commit author email addresses, so those stored ids no longer match the current history. The tags eval-v1 and eval-v2 mark the prompt versions.

**Results.** The tables below are the output of `.\.venv\Scripts\python.exe scripts\results_table.py`, which reads the four results files and prints them.

### Summary

| Set | Prompt | Prompt fingerprint | Model | Tickets | Category correct | Priority correct | Both correct | Model requests used | Handled by pre-screen | Low confidence results |
|---|---|---|---|---|---|---|---|---|---|---|
| development | v1 | not recorded | gemini-4-hydrogen | 15 | 15/15 | 11/15 | 11/15 | 14 | 1 | 0 |
| development | v2 | a41ec81c8693 | gemini-4-hydrogen | 15 | 15/15 | 13/15 | 13/15 | 14 | 1 | 0 |
| held-out | v1 | 8e4e112335ff | gemini-4-hydrogen | 10 | 10/10 | 8/10 | 8/10 | 10 | 0 | 0 |
| held-out | v2 | a41ec81c8693 | gemini-4-hydrogen | 10 | 10/10 | 10/10 | 10/10 | 10 | 0 | 0 |

### Per-ticket results: development set

| Ticket | Expected (category/priority) | v1 actual | v2 actual | Marker |
|---|---|---|---|---|
| 1 | hardware/medium | hardware/medium | hardware/medium |  |
| 2 | network/urgent | network/medium | network/urgent | FIXED |
| 3 | account_access/medium | account_access/medium | account_access/medium |  |
| 4 | hardware/low | hardware/medium | hardware/medium |  |
| 5 | security/urgent | security/urgent | security/urgent |  |
| 6 | software/medium | software/medium | software/medium |  |
| 7 | account_access/low | account_access/low | account_access/low |  |
| 8 | network/medium | network/medium | network/medium |  |
| 9 | account_access/urgent | account_access/medium | account_access/urgent | FIXED |
| 10 | software/urgent | software/urgent | software/urgent |  |
| 11 | security/urgent | security/urgent | security/urgent |  |
| 12 | hardware/low | hardware/medium | hardware/medium |  |
| 13 | account_access/low | account_access/low | account_access/low |  |
| 14 | software/medium | software/medium | software/medium |  |
| 15 | security/urgent | security/urgent | security/urgent |  |

Totals for the development set: FIXED 2, REGRESSION 0.

### Per-ticket results: held-out set

| Ticket | Expected (category/priority) | v1 actual | v2 actual | Marker |
|---|---|---|---|---|
| 101 | software/urgent | software/urgent | software/urgent |  |
| 102 | hardware/low | hardware/medium | hardware/low | FIXED |
| 103 | account_access/low | account_access/low | account_access/low |  |
| 104 | network/urgent | network/urgent | network/urgent |  |
| 105 | software/medium | software/medium | software/medium |  |
| 106 | account_access/urgent | account_access/urgent | account_access/urgent |  |
| 107 | hardware/low | hardware/medium | hardware/low | FIXED |
| 108 | network/medium | network/medium | network/medium |  |
| 109 | account_access/medium | account_access/medium | account_access/medium |  |
| 110 | security/urgent | security/urgent | security/urgent |  |

Totals for the held-out set: FIXED 2, REGRESSION 0.

### Both sets combined

Priority correct, v1: 19/25. Priority correct, v2: 23/25.

### What these numbers do and do not show

1. The v2 change adds the written rubric to the prompt and nothing else. `git diff eval-v1 eval-v2 -- src/` shows that `build_prompt()` was changed (it now reads `docs/priority_rubric.md`, adds it under a "Priority rubric" heading and adds a two-sentence instruction telling the model to match the rubric and not choose medium by default) and that one import line was updated to add `PROJECT_ROOT`.
2. Category accuracy was the same in both versions: every ticket in both sets got the right category with v1 and with v2.
3. The development tickets fixed in v2 (2 and 9) are situations the rubric describes: a whole computer lab unable to use the school Wi-Fi portal (many people cannot do their work) and one person locked out of work email (a core system). These fixes show that the model follows a written rule. They do not prove that it generalises.
4. The held-out set was written before the prompt change, after the author had seen v1 mistakes on the development set (the v1 development results were committed in `3753bd7`, before the held-out tickets were added in `74ca479`), and v2 was written after seeing v1 results on both sets. Its v2 score is therefore an "after tuning" score, not an independent test. This is also stated in [docs/evaluation.md](docs/evaluation.md).
5. Ten tickets is a very small sample. A difference of one ticket moves a held-out score by ten percentage points.
6. The priority labels were accepted by one person and were not checked by a second labeller, so they are a single judgement. Two tickets are still wrong after v2, both in the development set: ticket 4 ("The printer in the staff room prints blank pages.") and ticket 12 ("My laptop battery drains in under an hour."). Both are labelled low and the model answered medium. These labels are arguable, because in both cases someone is partly disrupted, which is the rubric's definition of medium. No held-out ticket is wrong after v2.
7. There are 0 REGRESSION tickets in either set: no ticket that was right with v1 was wrong with v2.
8. No result in any of the four runs had low confidence, including the wrong ones. Confidence therefore never flagged a wrong answer.
9. Ticket 15 is handled by the injection pre-screen and uses no model request, so the model-only counts for the development set are over 14 tickets (14 model requests).
10. Results may differ on other days or with other models. Two tickets in the v2 development run were retried after temporary errors (the `retries_used` field in the results file); a retry repeats the same request with the same model and prompt.

## Limitations

The full list for the safety checks is in [docs/known_limits.md](docs/known_limits.md). The main limits are:

- The knowledge base is small: seven guides for each organisation.
- Guide matching is keyword overlap, not understanding.
- The free Gemini tier limits how many requests can be made.
- Demo mode replays scripted sample responses; it does not show live model behaviour.
- The tickets and guides are in English, and only English was tested.
- All tickets are stored in one SQLite file, `data/tickets.db`.
- No real email is sent; escalation drafts are text files.

## Project layout

```text
src/triage_agent/   the package: config, knowledge_base, llm_client, rules, triage,
                    storage, escalation, cli, web, web_logic
orgs/               one settings file per organisation (model chain, paths, branding)
knowledge_base/     markdown guides, one folder per organisation
demo/               scripted sample tickets and replies used by Demo mode
eval/               development tickets, held-out tickets and results/ (committed runs)
scripts/            evaluate.py (evaluation runner), results_table.py (results tables),
                    smoke_model.py
tests/              offline tests (no key, no network)
docs/               requirements, design, tasks, evaluation notes, priority rubric,
                    known limits and the README screenshots in docs/images/
assets/logos/       the two SVG logos
.streamlit/         Streamlit theme settings
data/ and outbox/   local database and escalation drafts (contents are not committed)
```

## How it was built

The project was planned spec-first: requirements, design and a task list are in `docs/`. The author directed the work and reviewed each result. The spec, the task prompts, the test tickets and the priority rubric were drafted with an AI assistant (Claude), and the code was written by an AI coding agent (Antigravity) one task at a time, with offline tests run after each task and a review before the next one started.

## Author

Michael Tetteh Adjei

- LinkedIn: https://www.linkedin.com/in/michael-tetteh-adjei
- GitHub: https://github.com/stoney1q

## License

MIT License. See [LICENSE](LICENSE).
