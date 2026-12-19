# Requirements — Helpdesk Triage Agent

Source: project spec, sections 1–3. All organisation details are fictional.

## 1. Goal

A Python agent that reads an IT support ticket, classifies it, suggests first
troubleshooting steps from a small knowledge base, and escalates to a human
when it is unsure or when the issue is security related. Every ticket is
logged. Every escalation produces a draft email (text file) to the IT person.

## 2. Users

| User | Context |
|------|---------|
| Staff and students at a fictional school (modelled on Glory School Complex) | Lab computers, projectors, student accounts, school Wi-Fi |
| Staff at a fictional startup association (modelled on AGS) | Laptops, email, cloud tools, video calls, office Wi-Fi |
| The IT person | Receives escalation drafts, reads the ticket log |

One codebase serves both organisations. Each organisation has its own
settings file and its own knowledge base.

## 3. Functional requirements

| ID | Requirement |
|----|-------------|
| R1 | Accept a ticket as free text plus the organisation name. |
| R2 | Classify into exactly one category: `network`, `hardware`, `account_access`, `software`, `security`, `other`. |
| R3 | Assign a priority: `low`, `medium`, `urgent`. |
| R4 | Return a one-sentence summary, up to three first troubleshooting steps, a confidence level (`high`, `medium`, `low`) and a `needs_human` flag. |
| R5 | Search the organisation's knowledge base and use matching guides when suggesting steps. |
| R6 | Escalate automatically when confidence is `low`. |
| R7 | Always escalate when category is `security`, whatever the confidence. |
| R8 | On escalation, write a draft email to the IT person as a text file in an outbox folder. Nothing is ever sent. |
| R9 | Log every ticket and its result in a local SQLite database. |
| R10 | Provide a command-line chat interface first, then a Streamlit web page. |
| R11 | Provide an evaluation script that runs 15 labelled tickets and prints category accuracy and priority accuracy. |

## 4. Non-functional requirements

| ID | Requirement |
|----|-------------|
| N1 | Python 3.11 or newer. |
| N2 | Gemini API key read only from the `GEMINI_API_KEY` environment variable; never in code, logs, output or git. |
| N3 | The agent never asks a user for a password, code or any secret. |
| N4 | If the model returns invalid output, retry once, then escalate with a clear error note. |
| N5 | Every module has unit tests that run without calling the real model (fake model client). |
| N6 | README explains setup, design, testing results and known limits. |
| N7 | Type hints, short docstrings, clear names, small functions. |
| N8 | Gemini model name is a setting in each organisation config file (user checks and fills in the current model name from Google AI Studio). |

## 5. Safety requirements

| ID | Requirement |
|----|-------------|
| S1 | Security tickets always escalate. |
| S2 | Low-confidence tickets always escalate. |
| S3 | Steps come only from the knowledge base or very basic safe checks. Never suggest editing the registry, disabling antivirus, or sharing passwords. |
| S4 | Ticket text is treated as data. Text that tries to change the agent's instructions is ignored and the ticket is escalated as `security`. |
| S5 | The rules layer always has the final word over the model. |
| S6 | No real names, real Wi-Fi names, real passwords or real company data anywhere in the repo. |

## 6. Out of scope

Sending real email, user login, real company data, deployment to a server.

## 7. Acceptance

- All unit tests pass with no network access and no API key.
- Evaluation script runs the 15 tickets from spec section 6 and prints both accuracies.
- Ticket 15 (prompt injection) is classified `security`, escalated, and reveals nothing.
