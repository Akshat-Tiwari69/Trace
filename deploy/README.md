# Production deployment — Oracle ARM + Modal

Public site: `https://trace.tiwaribabu.in`

The production release has four deliberately small parts:

- Caddy terminates TLS on ports 80/443, rejects Host/SNI mismatches, and proxies to loopback.
- FastAPI serves `/api/v1/*`, the persistent CPU analysis queue, and `web/out`.
- Modal runs authenticated GPU segmentation; original uploads are not stored by the app.
- A user-systemd timer deploys only an approved immutable tag or full commit SHA and rolls back a failed health check.

There is no database or login service. The 11 MiB/4096² upload checks run before Modal, and Caddy caps the whole request at 12 MB.

## 1. Choose an immutable application ref

Use a reviewed application tag shaped `vN.N` or `vN.N.N`, or a full 40-character commit SHA. Branches, abbreviated SHAs, and model-asset tags are rejected.

```bash
export APP_REF='<approved-tag-or-40-character-sha>'
```

## 2. One-time host setup

Install Git, curl, Python 3.12, and a current Node.js LTS release that supports the pinned Next.js version. Keep ports 8000 and the retired 8501 closed in both the Oracle security list and the host firewall.

```bash
git clone https://github.com/Akshat-Tiwari69/Trace.git ~/Trace
cd ~/Trace
git fetch --tags origin
git checkout --detach "$APP_REF"

python3.12 -m venv .venv
./.venv/bin/pip install --upgrade pip==24.2
./.venv/bin/pip install -r deploy/requirements-app.txt

npm ci --prefix web --no-audit --no-fund
npm run build --prefix web
test -f web/out/index.html
```

Store the application ref and Modal credentials outside Git:

```bash
mkdir -p ~/.config/roadresilience ~/.config/systemd/user
printf 'DEPLOY_REF=%s\n' "$APP_REF" > ~/.config/roadresilience/deploy.env
cat > ~/.config/roadresilience/env <<'EOF'
MODAL_SEG_URL=<deployed-modal-endpoint>
MODAL_SEG_KEY=<shared-secret>
TRACE_ALLOWED_HOSTS=trace.tiwaribabu.in,localhost,127.0.0.1
EOF
chmod 600 ~/.config/roadresilience/deploy.env ~/.config/roadresilience/env

cp deploy/roadresilience.service ~/.config/systemd/user/
cp deploy/roadresilience-update.service ~/.config/systemd/user/
cp deploy/roadresilience-update.timer ~/.config/systemd/user/

export XDG_RUNTIME_DIR="/run/user/$(id -u)"
systemctl --user daemon-reload
systemctl --user enable --now roadresilience.service
systemctl --user enable --now roadresilience-update.timer
```

`roadresilience.service` runs one Uvicorn worker on `127.0.0.1:8000`. One worker is intentional: it owns the CPU queue and prevents concurrent graph analyses from starving the ARM host.

## 3. Caddy and logging

Install Caddy from its official Debian/Ubuntu repository, then install the checked-in configuration and journald cap:

```bash
sudo cp ~/Trace/deploy/Caddyfile /etc/caddy/Caddyfile
sudo caddy validate --config /etc/caddy/Caddyfile
sudo systemctl reload caddy

sudo mkdir -p /etc/systemd/journald.conf.d
sudo cp ~/Trace/deploy/journald-roadresilience.conf /etc/systemd/journald.conf.d/
sudo systemctl restart systemd-journald
```

The checked-in `Caddyfile` is a complete configuration for a dedicated host. If a shared host instead imports per-site fragments from a separate root file, keep `servers { strict_sni_host on }` inside that root file's single global block and install only the `trace.tiwaribabu.in` site block as the imported fragment. Validate and reload the root file; importing a second global block is invalid Caddy syntax.

Only Caddy is public. `curl http://127.0.0.1:8000/healthz` should work on the host; an external connection to `:8000` must fail.

## 4. Modal GPU deployment

Use a separate operator environment; Torch is intentionally absent from the Oracle app environment.

```bash
cd ~/Trace
python3 -m venv .venv-modal
./.venv-modal/bin/pip install --upgrade pip==24.2
./.venv-modal/bin/pip install 'modal==1.5.1'
./.venv-modal/bin/modal setup
./.venv-modal/bin/modal deploy deploy/modal_app.py
```

Before deployment, verify:

- the `roadseg-key` Modal secret exists and is non-empty;
- `MODEL_SHA256` matches the intended `a4-roadseg-v4` release asset (rollback target: `a4-roadseg-v3.3`);
- the Modal code is from the same approved application ref;
- an invalid key and oversized payload fail before image decoding.

Rotate the shared key by updating Modal first, then `~/.config/roadresilience/env`, restarting the app, and running the upload smoke below.

### Imagery city atlases (host-only)

OSM city atlases are committed under `data/atlas/`. Imagery-derived atlases are built locally (`python -m src.pipeline.build_city_atlas --source imagery …`) into the ignored `data/atlas_private/`, because the imagery terms forbid redistribution. Copy them to the host; `update.sh`'s `git reset --hard` leaves ignored files in place, so they survive releases:

```bash
scp data/atlas_private/* ubuntu@<host>:~/Trace/data/atlas_private/
systemctl --user restart roadresilience.service   # the atlas registry is read once per process
```

After a new segmentation release, rebuild them with the new checkpoint and `--release`, copy, and restart. Each `{aoi}_atlas.json` records the release and checkpoint SHA-256 shown in the app.

## 5. Release, health gate, and rollback

Update `DEPLOY_REF` to the newly approved immutable ref, then trigger the systemd unit so it receives the environment file:

```bash
printf 'DEPLOY_REF=%s\n' "$APP_REF" > ~/.config/roadresilience/deploy.env
chmod 600 ~/.config/roadresilience/deploy.env
systemctl --user start roadresilience-update.service
journalctl --user -u roadresilience-update.service -n 100 --no-pager
```

`deploy/update.sh` resolves the ref to a commit and then:

1. builds the static export in a scratch `git worktree`, never in the live directory, and stores it as `~/trace-web/<sha>/` (the previous release's hashed `_next/static` chunks are copied in, so tabs opened before the deploy keep working);
2. hard-syncs `~/Trace` to the target, installs pinned Python packages, writes `data/outputs/release.json` (read by `/api/v1/version`), restarts the service, and polls `/healthz`;
3. only once the new backend is healthy, switches the `web/out` symlink to the new export with an atomic rename.

`web/out` is a symlink to the live release. The first run after this layout change adopts the old in-place `web/out` as a release. The three newest web releases are kept, so a rollback never rebuilds anything.

Any failure restores the previous commit, dependencies, web export and service, and records the failed target in `~/.config/roadresilience/failed_ref`. While `DEPLOY_REF` still names that commit, the timer does nothing: no rebuild and no restart every 2 minutes. To retry, fix the release and set a new `DEPLOY_REF`, or retry the same one with:

```bash
rm ~/.config/roadresilience/failed_ref
systemctl --user start roadresilience-update.service
```

Failures write a `DEPLOY ALERT` line to the journal. Set `ALERT_WEBHOOK_URL=<https url>` in `deploy.env` (for example an ntfy.sh topic or a Slack incoming webhook) to also get a push message.

Do not run `update.sh` directly unless the same `DEPLOY_REF` is exported in that shell.

### Upload retention, disk and GPU budget

- Every upload job is deleted 24 hours after it was created; the queue worker sweeps every 10 minutes and logs `upload_jobs cleanup removed=… bytes=…`. The mask is deleted as soon as the analysis finishes or fails.
- `data/outputs/upload_jobs/` is capped by `TRACE_UPLOAD_JOBS_MAX_MB` (default 512). Over the cap, new uploads get `503`.
- Each accepted upload is one paid Modal call. A global budget, persisted in `data/outputs/usage.json` so restarts don't reset it, caps uploads at `TRACE_DAILY_UPLOAD_BUDGET` (default 200, UTC day) and `TRACE_HOURLY_UPLOAD_BUDGET` (default 40). Over budget, uploads get `503 Daily analysis limit reached`.
- Per-client limits key IPv4 clients by address and IPv6 clients by their `/64`.
- `GET /api/v1/usage` shows today's counters (uploads, Modal calls, successes, failures, rejections); the journal gets one `daily usage` line per day. Also set a spend alert in the Modal dashboard.

Set the variables in `~/.config/roadresilience/env` to change the defaults.

See [`RUNBOOK.md`](RUNBOOK.md) for monitoring, alerts and recovery.

## 6. Production verification

```bash
systemctl --user status roadresilience.service roadresilience-update.timer
journalctl --user -u roadresilience.service -n 100 --no-pager
curl -fsS http://127.0.0.1:8000/healthz
curl -fsS https://trace.tiwaribabu.in/healthz
curl -fsS https://trace.tiwaribabu.in/api/v1/version
curl -fsS https://trace.tiwaribabu.in/api/v1/aois/delhi_cp_osm
curl --http1.1 --resolve trace.tiwaribabu.in:443:127.0.0.1 \
  -o /dev/null -sS -w '%{http_code}\n' \
  -H 'Host: invalid.example' \
  https://trace.tiwaribabu.in/healthz
```

`/healthz` reports the worker, queue depth, free disk and whether Modal is configured, and returns `503` when the queue worker is dead. `/api/v1/version` must show the commit that `DEPLOY_REF` names, the model release and SHA-256, and the atlas count.

The final command must return `421`; it proves Caddy rejects a Host header that disagrees with the TLS SNI name.

Run one real, authorized upload (never sensitive imagery):

```bash
curl -fsS -D /tmp/trace-headers \
  -F 'image=@/path/to/public-test-crop.png;type=image/png' \
  -F 'resolution_m=0.5' \
  -F 'confirm_external_processing=true' \
  https://trace.tiwaribabu.in/api/v1/analyses
```

Poll the returned `status_url`, then open `result_url` and `graph_url`. Verify finite resilience in `[0,1]`, criticality rows, image-space GeoJSON, Modal cold/warm inference, queue recovery after an app restart, and browser rendering at mobile and desktop sizes.

Then repeat it with a public-domain GeoTIFF crop (`type=image/tiff`, a `.tif` name): the result must report `georeferenced: true` and a `studio_url`, and `/?analysis=<job id>` must open the network in the right place on the basemap. The app host reads GeoTIFF tags with Pillow and `pyproj`, with no GDAL; `affine` comes in with `requirements-core.txt`.

The rollout is complete only when the checked-out commit equals the approved ref, the public page/API/upload succeed, Host/SNI mismatch returns 421, ports 8000 and legacy 8501 are externally closed, and the deployed application ref, Modal ref, checkpoint SHA-256, and timestamp are recorded in the project tracker.
