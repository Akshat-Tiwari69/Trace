# Contributing to TRACE

Thanks for your interest. TRACE has one owner, Akshat, who reviews every change.

> **License:** the repository has no code license yet ([#171](https://github.com/Akshat-Tiwari69/Trace/issues/171)), so outside contributions cannot be accepted until one is chosen. Issues and bug reports are welcome now.

## Set up

Follow [SETUP.md](SETUP.md). The app runs on the committed city atlases without a GPU, a model checkpoint or any secret.

## Branches and pull requests

- Branch from `dev` as `akshat/<task-id>-<slug>`.
- Open the pull request into `dev`. Never open one into `main`: `main` is updated only by the owner's release stage-gate.
- Link the issue the PR closes, and fill in the [pull request template](.github/PULL_REQUEST_TEMPLATE.md).
- Record what you learned: progress in [docs/Tracker.md](docs/Tracker.md), metrics in [docs/Evaluation.md](docs/Evaluation.md), research and negative results in [docs/Research.md](docs/Research.md).

## Ground rules

- Resilience is baseline-normalized global efficiency; never a raw average-path-length ratio.
- PyTorch only, fine-tuning pretrained models only. Graph analysis and the app host stay CPU-only.
- No secrets, raw imagery, restricted datasets or model checkpoints in Git.
- Do not invent results. Keep changes small and readable.

The full rules are in [docs/Rules.md](docs/Rules.md).

## Checks to run

```bash
python -m pytest tests/ -q          # Python tests (CI also measures coverage)
python -m ruff check src tests deploy
python -m mypy
cd web
npm run typecheck && npm run lint && npm test
npm run build && npm run budget     # static export and bundle budgets
npm run test:e2e                    # browser journeys (Playwright)
```

CI runs all of these plus full-stack browser journeys, Lighthouse, `pip-audit`, `npm audit` and CodeQL.
