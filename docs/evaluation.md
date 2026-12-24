# Evaluation Notes — Helpdesk Triage Agent

This project includes a small labelled evaluation set in `eval/tickets.json`
(the 15 tickets from section 6 of the spec) and a runner at
`scripts/evaluate.py`.

## Honest limits of this evaluation

- **Small set:** 15 tickets is a smoke-sized sample, not a statistical
  benchmark. One ticket changes accuracy by about 6.7 percentage points, so any
  score is **indicative only**.
- **Visible during authoring:** These 15 tickets were visible when the knowledge
  base guides, prompt, and safety rules were designed (even though guide
  wording deliberately avoided copying ticket phrasing). Treat results as a
  regression/sanity check rather than an unseen holdout test.
- **One model per results file:** Each file in
  `eval/results/<model>-<YYYY-MM-DD>.json` records a single model with no
  fallback (`model_override`), so scores stay directly attributable to that
  model. `--resume` refuses to mix two different models in one file.
- **Track changes honestly:** If you edit prompts, guides, or rules after
  looking at evaluation results, record that as a change and re-run as a new
  measurement — never present a tuned re-run as the original first score.

## Held-out set

- `eval/heldout_tickets.json` contains 10 fresh tickets (IDs `101`–`110`, 5 per
  organisation) written and labelled by the same person who wrote
  `docs/priority_rubric.md`, **before any prompt change**.
- Once the first prompt change is made using the original 15 tickets in
  `eval/tickets.json`, those 15 tickets become a **development set** (for
  tuning and regression checks).
- The score on `eval/heldout_tickets.json` is the honest number to quote for
  how well the triage agent generalises to unseen tickets.

## Prompt v2

- **What changed:** `build_prompt()` in `src/triage_agent/llm_client.py` now
  loads the full text of `docs/priority_rubric.md` directly and inserts it in a
  `Priority rubric:` section before the reference guides and `<ticket>`
  delimiters, followed by the instruction: *"Choose the priority whose
  definition in the rubric matches the ticket. Do not choose medium by default:
  use low when the rubric's low definition fits, and urgent when the rubric's
  urgent definition fits."*
- **Prompt fingerprints:**
  - v1 (old): `8e4e112335ff`
  - v2 (new): `a41ec81c8693`
- **Honest tuning disclosure:** v2 was written **after** inspecting v1 results
  on both `eval/tickets.json` (15 tickets) and `eval/heldout_tickets.json`
  (10 tickets). Both sets were used while deciding to make this change, so any
  v2 held-out score must be reported as **"after tuning"** rather than an
  independent unseen test.

## Patience mode

`scripts/evaluate.py` supports optional `--patience N` (default `0`) and
`--max-attempts M` (default unlimited when `--patience` is `0`; `2 ×` tickets
needing a model request when `--patience > 0`). Patience mode only repeats the
exact same request with the same model and prompt after temporary server errors
(`overloaded`: waits `60s`, `120s`, `240s`, … up to `N` retries; `rate_limited`:
waits `65s` and retries once only). It never retries `invalid_output`,
`unavailable`, or configuration errors, and never changes the prompt, model, or
scoring.
