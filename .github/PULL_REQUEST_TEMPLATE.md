## What and why

<!-- What changes, and the problem it solves. -->

Closes #

## How it was verified

<!-- Tests added or run, and their results. For model or metric changes, the frozen gate in docs/Evaluation.md. -->

## Checklist

- [ ] The PR targets `dev`, not `main`.
- [ ] Python tests, `ruff` and `mypy` pass; web typecheck, lint, unit tests, build and budgets pass if `web/` changed.
- [ ] Artifact contracts in `docs/Tracker.md` §4 are unchanged, or the change is documented and tested on both sides.
- [ ] `docs/Tracker.md` (§6 and a §10 entry) and any evidence docs are updated.
- [ ] No secrets, raw imagery, restricted data or checkpoints are committed.
- [ ] `CLAUDE.md` and `AGENTS.md` are still in sync, if either changed.
