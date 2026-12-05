# FIREFLY — agent instructions

**Code:** 145-00  ·  **Purpose:** Neuraffica 'Fly Brain & Tiny Machines' BioCompute hackathon entry: a fruit-fly-connectome-shaped tiny network that beats a same-size baseline at an edge vision task, run on a device.

This project inherits the CRISPAI **Golden Rules**. Read them before acting (path computed at
scaffold time relative to this project, so it stays correct under any layout/base):
`../XXX-XX-CRISPAI-UBER/governance/GOLDEN_RULES.md`

## Quick facts
- **Environment:** shared `vanilla` env via `.venv` symlink. Do not create a per-project env.
  If you add dependencies, declare them in `pyproject.toml` and (if they enrich vanilla) log
  them in the uber repo's `governance/ENVIRONMENTS.md`.
- **Git remote:** one repo per NAME → `github.com/CRISPAI/FIREFLY`. Work on a branch.
- **Layout:** standard CRISPAI layout (`src/firefly/`, `tests/`, `docs/`).
- **Model:** pick per the uber `registry/MODELS_INVENTORY.md`.

## Commands
- Activate env: `source .venv/bin/activate`
- Test: `pytest`
- Lint: `ruff check .`

## The dashboard (Golden Rule §11)
`STATUS.html` is **the** dashboard for this project — one page, and everything the project produces
is one click from it. When you build something durable, link it there. When you change anything
worth committing, bump `version` in `version.json` and prepend a history entry; the page reads that
file at load time and shows the revision in its header. Never type a revision number into the HTML.

## Project-specific notes
<!-- Add gotchas, commands, and exceptions to Golden Rules (with reasons) here. -->
