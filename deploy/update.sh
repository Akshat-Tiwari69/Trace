#!/usr/bin/env bash
# Resolve an approved immutable target, build it off to the side, switch to it,
# restart, health-check, and roll back on failure.
# Run by roadresilience-update.timer (user systemd) every ~2 min. No sudo needed.
#
# Release layout (see deploy/README.md §5):
#   ~/trace-web/<sha>/      one static export per release, built in a scratch
#                           worktree so the live site is never rebuilt in place
#   ~/Trace/web/out         symlink to the live export, switched atomically
#   ~/.config/roadresilience/failed_ref
#                           the last target that failed; it is not retried until
#                           DEPLOY_REF changes or an operator deletes this file
set -euo pipefail

REPO="$HOME/Trace"
WEB_RELEASES="${TRACE_WEB_RELEASES:-$HOME/trace-web}"
STATE_DIR="$HOME/.config/roadresilience"
FAILED_REF_FILE="$STATE_DIR/failed_ref"
KEEP_WEB_RELEASES=3
cd "$REPO"

# Public production must opt into an explicit release ref. The service reads it
# from ~/.config/roadresilience/deploy.env; refusing an empty value prevents an
# accidental return to continuously shipping the checked-out dev branch.
DEPLOY_REF="${DEPLOY_REF:-}"
if [[ "$DEPLOY_REF" =~ ^[0-9a-fA-F]{40}$ ]]; then
    TARGET_REF="${DEPLOY_REF}^{commit}"
elif [[ "$DEPLOY_REF" =~ ^v[0-9]+\.[0-9]+(\.[0-9]+)?$ ]]; then
    TARGET_REF="refs/tags/${DEPLOY_REF}^{commit}"
else
    echo "DEPLOY_REF must be an immutable application release tag or full 40-character commit SHA" >&2
    exit 2
fi

git fetch --quiet --tags origin

if ! TARGET="$(git rev-parse --verify "$TARGET_REF" 2>/dev/null)"; then
    echo "DEPLOY_REF does not resolve to a commit: $DEPLOY_REF" >&2
    exit 2
fi
LOCAL="$(git rev-parse @)"

if [ "$LOCAL" = "$TARGET" ]; then
    exit 0   # already up to date
fi

# A target that already failed is not retried every 2 minutes: that loop
# restarted the service and rebuilt the site on every tick (#164).
if [ -f "$FAILED_REF_FILE" ] && [ "$(cat "$FAILED_REF_FILE")" = "$TARGET" ]; then
    exit 0
fi

echo "$(date -Is) update: ${LOCAL:0:8} -> ${TARGET:0:8}"

# Optional alert hook: set ALERT_WEBHOOK_URL in deploy.env (ntfy, Slack, ...).
alert() {
    echo "$(date -Is) DEPLOY ALERT: $1" >&2
    if [ -n "${ALERT_WEBHOOK_URL:-}" ]; then
        curl -fsS -m 10 -H 'Content-Type: text/plain' \
            --data "Trace deploy: $1" "$ALERT_WEBHOOK_URL" >/dev/null 2>&1 || true
    fi
}

mark_failed() {
    mkdir -p "$STATE_DIR"
    printf '%s\n' "$TARGET" > "$FAILED_REF_FILE"
    alert "$1 Target ${TARGET:0:8} is marked failed and will not be retried until DEPLOY_REF changes or $FAILED_REF_FILE is deleted."
}

# Point web/out at a release directory with an atomic rename, so a request
# always sees either the old or the new export, never a half-written one.
switch_web() {
    ln -sfn "$1" web/out.next
    mv -Tf web/out.next web/out
}

# --- 1. Build the new static export off to the side --------------------------
mkdir -p "$WEB_RELEASES"
# First run after the layout change: adopt the in-place export as a release.
if [ -d web/out ] && [ ! -L web/out ]; then
    mv web/out "$WEB_RELEASES/$LOCAL"
    switch_web "$WEB_RELEASES/$LOCAL"
fi
PREVIOUS_WEB="$(readlink -f web/out 2>/dev/null || true)"
NEW_WEB="$WEB_RELEASES/$TARGET"
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/trace-stage.XXXXXX")"
cleanup_stage() {
    git worktree remove --force "$STAGE" >/dev/null 2>&1 || rm -rf "$STAGE"
}
trap 'trap - ERR; cleanup_stage; mark_failed "web build failed; the live site was not touched."; exit 1' ERR

if [ ! -f "$NEW_WEB/index.html" ]; then
    git worktree add --detach --quiet "$STAGE" "$TARGET"
    npm ci --prefix "$STAGE/web" --no-audit --no-fund
    npm run build --prefix "$STAGE/web"
    test -f "$STAGE/web/out/index.html"
    rm -rf "$NEW_WEB.tmp"
    cp -a "$STAGE/web/out" "$NEW_WEB.tmp"
    # Keep the previous release's hashed chunks so tabs opened before the
    # deploy can still load them (names are content hashes, so no clashes).
    if [ -n "$PREVIOUS_WEB" ] && [ -d "$PREVIOUS_WEB/_next/static" ]; then
        cp -an "$PREVIOUS_WEB/_next/static/." "$NEW_WEB.tmp/_next/static/"
    fi
    mv -T "$NEW_WEB.tmp" "$NEW_WEB"
fi
cleanup_stage
trap - ERR

# --- 2. Switch the Python app, restart, health-gate --------------------------
export XDG_RUNTIME_DIR="/run/user/$(id -u)"

healthy() {
    for _ in 1 2 3 4 5 6; do
        sleep 5
        if curl -fsS http://127.0.0.1:8000/healthz >/dev/null 2>&1 \
            && curl -fsS http://127.0.0.1:8000/ >/dev/null 2>&1; then
            return 0
        fi
    done
    return 1
}

write_release() {
    mkdir -p data/outputs
    printf '{"commit": "%s", "tag": %s, "deployed_utc": "%s"}\n' \
        "$1" "$2" "$(date -u -Is)" > data/outputs/release.json.tmp
    mv -f data/outputs/release.json.tmp data/outputs/release.json
}

rollback() {
    trap - ERR
    set +e
    echo "$(date -Is) ERROR: deploy of ${TARGET:0:8} failed; rolling back to ${LOCAL:0:8}" >&2
    if [ -n "$PREVIOUS_WEB" ]; then switch_web "$PREVIOUS_WEB"; fi
    git reset --hard --quiet "$LOCAL"
    ./.venv/bin/pip install -q -r deploy/requirements-app.txt || true
    write_release "$LOCAL" null
    systemctl --user restart roadresilience.service || true
    if healthy; then
        mark_failed "deploy failed; rolled back to ${LOCAL:0:8}, which is healthy."
    else
        mark_failed "deploy failed AND the rollback to ${LOCAL:0:8} is unhealthy. Manual intervention required."
    fi
    exit 1
}
trap rollback ERR

# Deploy checkout is read-only — hard-sync beats pull (no merge state to break).
git reset --hard --quiet "$TARGET"
./.venv/bin/pip install -q -r deploy/requirements-app.txt
TAG_JSON=null
if [[ "$DEPLOY_REF" =~ ^v ]]; then TAG_JSON="\"$DEPLOY_REF\""; fi
write_release "$TARGET" "$TAG_JSON"
systemctl --user restart roadresilience.service
healthy || false   # a failed health gate triggers the rollback trap

# The new backend is healthy: publish the new web export, then check it.
switch_web "$NEW_WEB"
curl -fsS http://127.0.0.1:8000/ >/dev/null
trap - ERR

rm -f "$FAILED_REF_FILE"
echo "$(date -Is) restarted roadresilience @ ${TARGET:0:8} (healthy)"

# Keep the newest few web releases (the live one always survives).
LIVE_WEB="$(readlink -f web/out)"
ls -1dt "$WEB_RELEASES"/*/ 2>/dev/null | tail -n +$((KEEP_WEB_RELEASES + 1)) | while read -r old; do
    [ "$(readlink -f "$old")" = "$LIVE_WEB" ] || rm -rf "$old"
done
