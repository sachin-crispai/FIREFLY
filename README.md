# FIREFLY

**Code:** 145-00  ·  **Created:** 2026-12-05

> Neuraffica 'Fly Brain & Tiny Machines' BioCompute hackathon entry: a fruit-fly-connectome-shaped tiny network that beats a same-size baseline at an edge vision task, run on a device.

## Setup
```bash
source .venv/bin/activate     # shared CRISPAI 'vanilla' env
pytest                        # run tests
```

Dependencies are declared in `pyproject.toml` and installed into the shared `vanilla` env.

## Layout
```
src/firefly/   # source
tests/             # tests (test_smoke.py must pass)
docs/              # ARCHITECTURE.md and more
```

## Conventions
This project follows the CRISPAI Golden Rules (naming, git one-repo-per-name, shared env,
Definition of Done). See `CLAUDE.md` and the uber repo's `governance/`.
