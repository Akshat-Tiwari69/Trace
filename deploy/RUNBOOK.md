# Operations runbook

What to do when trace.tiwaribabu.in is down or degraded, and how to rebuild it from nothing. Setup details live in [`README.md`](README.md); this file is the short path for a bad day.

## Monitoring and alerts

| Check | Where | How often | Alerts by |
|---|---|---|---|
| `GET /healthz` (worker alive, queue depth, free disk, Modal configured) and `GET /api/v1/aois` | `.github/workflows/uptime.yml` | every 5 minutes | opening (or commenting on) a GitHub issue labelled `outage`; GitHub emails the repository owner |
| Synthetic `POST /api/v1/simulations` on `delhi_cp_osm` | same workflow | daily | same |
| Public test upload through Modal (covers the GPU path and the shared key) | same workflow, `weekly-upload` job | weekly | same |
| Failed deploys | `deploy/update.sh` | each deploy | `DEPLOY ALERT` journal line, plus `ALERT_WEBHOOK_URL` if set |
| GPU spend | Modal dashboard | — | set a spend limit/alert there |

The workflow closes its own issue when the checks pass again. Scheduled workflows only run from the default branch, so monitoring starts once this file is on `main`. You can run it by hand from the Actions tab (`workflow_dispatch`).

`/healthz` returns `503` with `"status": "degraded"` when the queue worker thread is dead. `/api/v1/usage` shows today's upload counts against the budget.

## First five minutes

```bash
ssh ubuntu@<host>
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
systemctl --user status roadresilience.service roadresilience-update.timer
journalctl --user -u roadresilience.service -n 200 --no-pager
journalctl --user -u roadresilience-update.service -n 100 --no-pager | grep -E 'ALERT|ERROR' || true
curl -sS http://127.0.0.1:8000/healthz; echo
sudo systemctl status caddy --no-pager
df -h ~ ; free -m
```

- **Local `/healthz` fine, public fails:** Caddy, TLS or the network path. `sudo journalctl -u caddy -n 100`, check the Oracle security list (80/443 open), and `curl -v https://trace.tiwaribabu.in/healthz` from outside. A certificate problem shows in the Caddy log; Caddy renews on its own once 80/443 are reachable.
- **`/healthz` is 503 (worker dead) or the app is down:** `systemctl --user restart roadresilience.service`. Queued and running jobs survive a restart.
- **Disk full:** `du -sh ~/Trace/data/outputs/upload_jobs ~/trace-web/* ~/.cache/pip ~/.npm`. Upload jobs older than 24 h are deleted automatically; old web releases beyond three are pruned on each deploy. `journalctl --vacuum-size=200M` frees journal space.
- **Uploads fail, everything else works:** check `modal_configured` in `/healthz`, then the Modal dashboard (endpoint deployed, not over spend limit), then the shared key below.
- **A deploy failed:** the previous release is already serving. Read the `DEPLOY ALERT` line, fix the release, set a new `DEPLOY_REF` (or delete `~/.config/roadresilience/failed_ref` to retry the same one).

## Roll back the app

Set `DEPLOY_REF` in `~/.config/roadresilience/deploy.env` to the previous good tag or SHA (shown as `rollback` in the Tracker's deploy log) and run `systemctl --user start roadresilience-update.service`. The previous web export is still on disk, so nothing is rebuilt.

## Roll the model back to v3.3

1. In `deploy/modal_app.py`, set `MODEL_URL` to `…/releases/download/a4-roadseg-v3.3/road_v3_3.pt`, `MODEL_PATH` to `/model/road_v3_3.pt`, and `MODEL_SHA256` to `944ae64e0156046db643f9805688eeb9563bce579e9c06f0156ae6a55cb8bc12` (the rollback values recorded in that file).
2. `./.venv-modal/bin/modal deploy deploy/modal_app.py` from the operator machine.
3. Run the upload smoke in `README.md` §6 and record the change in the Tracker. The imagery atlases in `data/atlas_private/` were built with v4; rebuild them with v3.3 or leave them labelled as v4.

## Rotate the Modal key

1. `modal secret create roadseg-key ROADSEG_KEY=<new-random-value> --force` (operator machine).
2. Update `MODAL_SEG_KEY` in `~/.config/roadresilience/env` on the host.
3. `systemctl --user restart roadresilience.service` and run the upload smoke. Between steps 1 and 3 uploads fail with 502; everything else keeps working.

## Rebuild the host from scratch

1. Create an Ubuntu ARM VM, open 22/80/443 only, point the DNS `A` record at it.
2. Follow `README.md` §2 (packages, clone, venv, units, `deploy.env`, `env`) and §3 (Caddy, journald).
3. Restore the host-only files from backup (below) into the same paths.
4. `systemctl --user start roadresilience-update.service`, then run every check in `README.md` §6.

### Host-only files and their backups

These are not in Git. Keep a copy on the operator machine (and ideally one more place), and refresh it whenever they change.

| File | Source of truth | How to restore |
|---|---|---|
| `~/.config/roadresilience/env` (Modal URL + key) | Modal dashboard (URL) and the `roadseg-key` secret | recreate by hand; rotate the key if the old copy is lost |
| `~/.config/roadresilience/deploy.env` | the release you mean to run | `printf 'DEPLOY_REF=%s\n' <tag> > …` |
| `~/Trace/data/atlas_private/` (13 imagery atlases) | operator machine `data/atlas_private/`; rebuildable with `python -m src.pipeline.build_city_atlas --source imagery --checkpoint models/road_v4.pt --release a4-roadseg-v4` | `scp data/atlas_private/* ubuntu@<host>:~/Trace/data/atlas_private/`, then restart the service |
| `~/Trace/data/outputs/usage.json` | — | optional; losing it only resets today's upload budget |

Upload jobs are deliberately not backed up: they expire after 24 hours.
