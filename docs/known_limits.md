# Known Limits — Helpdesk Triage Agent

1. **Prompt-injection pattern checks miss cleverly worded or translated attacks.**
   `screen_ticket()` uses Unicode NFKC normalisation plus fixed regular-expression
   patterns. It catches common overrides, secret requests, role-change phrasing,
   and text evasions (case changes, extra spaces, zero-width/control characters,
   full-width text), but it can miss paraphrased, indirect, or non-English
   attacks. That is why the prompt also isolates ticket text inside
   `<ticket>...</ticket>` delimiters and the rules layer enforces escalation
   after the model responds.

2. **The unsafe-step filter is a keyword filter, so it is a safety net, not a guarantee.**
   It blocks recognised risky phrases (registry edits, disabling security tools,
   sharing/entering passwords or codes, cleanup/remote-access tools, running
   commands as administrator), while keeping explicit "do not"/"never" warnings.
   Novel phrasing or indirect instructions could slip past it, so human IT review
   remains essential for escalated tickets.
