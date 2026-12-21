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
