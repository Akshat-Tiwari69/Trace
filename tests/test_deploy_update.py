"""Behavior checks for the immutable deployment-ref gate."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest


def _run_update(tmp_path: Path, deploy_ref: str) -> subprocess.CompletedProcess[bytes]:
    home = tmp_path / "home"
    repo = home / "Trace"
    fake_bin = tmp_path / "bin"
    repo.mkdir(parents=True)
    fake_bin.mkdir()
    git = fake_bin / "git"
    git.write_text(
        "#!/usr/bin/env bash\n"
        "case \"$1\" in\n"
        "  fetch) exit 0 ;;\n"
        "  rev-parse)\n"
        "    [[ \"$DEPLOY_REF\" == v9.9 && \"$2\" != @ ]] && exit 1\n"
        "    printf '%s\\n' \"$FAKE_COMMIT\" ;;\n"
        "  *) exit 99 ;;\n"
        "esac\n",
        newline="\n",
    )
    git.chmod(0o755)

    env = os.environ.copy()
    env.update({
        "DEPLOY_REF": deploy_ref,
        "FAKE_COMMIT": "1" * 40,
        "HOME": home.as_posix(),
    })
    script = Path(__file__).parents[1] / "deploy" / "update.sh"
    bash = Path(os.environ["ProgramFiles"]) / "Git/bin/bash.exe" if os.name == "nt" else "bash"
    bin_path = (
        f"/{fake_bin.drive[0].lower()}{fake_bin.as_posix()[2:]}"
        if os.name == "nt" else fake_bin.as_posix()
    )
    return subprocess.run(
        [bash, "-c", 'export PATH="$1:$PATH"; bash "$2"', "_",
         bin_path, script.as_posix()],
        env=env, capture_output=True,
    )


@pytest.mark.parametrize("deploy_ref", [
    "dev", "main", "feature/next", "abc1234", "a4-roadseg-v3.2", "v1.2.3^{commit}",
])
def test_update_rejects_moving_or_unapproved_refs(tmp_path, deploy_ref):
    result = _run_update(tmp_path, deploy_ref)
    assert result.returncode == 2
    assert b"immutable application release tag or full 40-character commit SHA" in result.stderr


@pytest.mark.parametrize("deploy_ref", ["v1.0", "v1.2.3", "a" * 40])
def test_update_accepts_application_tags_and_full_shas(tmp_path, deploy_ref):
    assert _run_update(tmp_path, deploy_ref).returncode == 0


def test_update_rejects_release_tag_that_does_not_resolve(tmp_path):
    result = _run_update(tmp_path, "v9.9")
    assert result.returncode == 2
    assert b"does not resolve to a commit" in result.stderr


def test_update_builds_static_export_and_health_checks_fastapi():
    script = (Path(__file__).parents[1] / "deploy" / "update.sh").read_text()
    assert 'npm ci --prefix "$STAGE/web"' in script
    assert 'npm run build --prefix "$STAGE/web"' in script
    assert 'test -f "$STAGE/web/out/index.html"' in script
    assert "http://127.0.0.1:8000/healthz" in script
    assert "http://127.0.0.1:8000/" in script
    assert "8501" not in script


def test_runtime_units_bind_fastapi_to_loopback_and_caddy():
    root = Path(__file__).parents[1]
    unit = (root / "deploy" / "roadresilience.service").read_text()
    caddy = (root / "deploy" / "Caddyfile").read_text()
    assert "uvicorn src.app.api:app" in unit
    assert "--host 127.0.0.1 --port 8000 --workers 1" in unit
    assert "EnvironmentFile=%h/.config/roadresilience/env" in unit
    assert "ReadWritePaths=%h/Trace/data/outputs" in unit
    assert "PrivateDevices=" not in unit
    update_unit = (root / "deploy" / "roadresilience-update.service").read_text()
    assert "ExecStart=/usr/bin/bash %h/Trace/deploy/update.sh" in update_unit
    assert "TimeoutStartSec=20min" in update_unit
    assert "strict_sni_host on" in caddy
    assert "reverse_proxy 127.0.0.1:8000" in caddy
    assert "Strict-Transport-Security" in caddy
    assert "8501" not in unit + caddy


def test_modal_endpoint_bounds_request_before_json_decode():
    source = (Path(__file__).parents[1] / "deploy" / "modal_app.py").read_text()
    assert "async for chunk in request.stream()" in source
    assert source.index("guard.check_key(") < source.index("request.stream()")
    assert source.index("request.stream()") < source.index("guard.parse_image_bytes(")
    assert "docs=False" in source and "docs=True" not in source


# --- Full transaction with fake git/npm/curl/systemctl (#164) -----------------

FAKE_TOOLS = {
    # git: the checked-out commit lives in $FAKE_STATE/head.
    "git": r"""
case "$1" in
  fetch) exit 0 ;;
  rev-parse)
    if [ "$2" = @ ]; then cat "$FAKE_STATE/head"; else printf '%s\n' "$FAKE_TARGET"; fi ;;
  reset) printf '%s\n' "$4" > "$FAKE_STATE/head"; echo "reset $4" >> "$FAKE_STATE/log" ;;
  worktree)
    if [ "$2" = add ]; then mkdir -p "$5/web"; else rm -rf "$4"; fi ;;
  *) exit 99 ;;
esac
""",
    "npm": r"""
echo "npm $*" >> "$FAKE_STATE/log"
if [ "$1" = run ] && [ "$2" = build ]; then
  [ -n "${FAKE_BUILD_FAILS:-}" ] && exit 1
  mkdir -p "$4/out/_next/static" && echo "build $FAKE_TARGET" > "$4/out/index.html"
  echo "$FAKE_TARGET" > "$4/out/_next/static/chunk-$FAKE_TARGET.js"
fi
""",
    # curl: /healthz fails while the unhealthy commit is checked out.
    "curl": r"""
for arg in "$@"; do case "$arg" in
  */healthz) [ "$(cat "$FAKE_STATE/head")" = "${FAKE_BAD:-none}" ] && exit 22 ;;
esac; done
exit 0
""",
    "systemctl": 'echo "systemctl $*" >> "$FAKE_STATE/log"',
    "sleep": "exit 0",
}


def _deploy_env(tmp_path: Path) -> tuple[Path, Path, dict]:
    home = tmp_path / "home"
    repo = home / "Trace"
    state = tmp_path / "state"
    fake_bin = tmp_path / "bin"
    for path in (repo / ".venv" / "bin", repo / "web", state, fake_bin):
        path.mkdir(parents=True, exist_ok=True)
    for name, body in FAKE_TOOLS.items():
        tool = fake_bin / name
        tool.write_text("#!/usr/bin/env bash\n" + body, newline="\n")
        tool.chmod(0o755)
    pip = repo / ".venv" / "bin" / "pip"
    pip.write_text("#!/usr/bin/env bash\nexit 0\n", newline="\n")
    pip.chmod(0o755)
    (state / "head").write_text("a" * 40 + "\n")
    # The pre-layout, in-place export that the first run adopts.
    (repo / "web" / "out" / "_next" / "static").mkdir(parents=True)
    (repo / "web" / "out" / "index.html").write_text("old")
    (repo / "web" / "out" / "_next" / "static" / "chunk-old.js").write_text("old")
    env = os.environ.copy()
    env.update({"HOME": home.as_posix(), "FAKE_STATE": state.as_posix(),
                "PATH": f"{fake_bin}:{env['PATH']}", "TMPDIR": tmp_path.as_posix()})
    return repo, state, env


def _deploy(env: dict, target: str, **extra: str) -> subprocess.CompletedProcess[str]:
    script = Path(__file__).parents[1] / "deploy" / "update.sh"
    return subprocess.run(
        ["bash", script.as_posix()],
        env={**env, "DEPLOY_REF": target, "FAKE_TARGET": target, **extra},
        capture_output=True, text=True,
    )


pytestmark_posix = pytest.mark.skipif(os.name == "nt", reason="bash release flow")


@pytestmark_posix
def test_failed_target_rolls_back_and_is_not_retried_until_the_ref_changes(tmp_path):
    repo, state, env = _deploy_env(tmp_path)
    bad, good = "b" * 40, "c" * 40

    first = _deploy(env, bad, FAKE_BAD=bad)
    assert first.returncode == 1
    assert (state / "head").read_text().strip() == "a" * 40  # rolled back
    failed_ref = Path(env["HOME"]) / ".config/roadresilience/failed_ref"
    assert failed_ref.read_text().strip() == bad
    assert "DEPLOY ALERT" in first.stderr
    # The live site never switched to the failed release.
    assert (repo / "web" / "out" / "index.html").read_text() == "old"

    (state / "log").write_text("")
    again = _deploy(env, bad, FAKE_BAD=bad)
    assert again.returncode == 0
    assert (state / "log").read_text() == ""  # no reset, build or restart

    fixed = _deploy(env, good)
    assert fixed.returncode == 0, fixed.stderr
    assert (state / "head").read_text().strip() == good
    assert not failed_ref.exists()
    assert (repo / "web" / "out").is_symlink()
    assert (repo / "web" / "out" / "index.html").read_text().strip() == f"build {good}"
    release = (repo / "data" / "outputs" / "release.json").read_text()
    assert good in release


@pytestmark_posix
def test_failed_web_build_leaves_the_live_site_and_app_untouched(tmp_path):
    repo, state, env = _deploy_env(tmp_path)
    result = _deploy(env, "d" * 40, FAKE_BUILD_FAILS="1")
    assert result.returncode == 1
    assert (state / "head").read_text().strip() == "a" * 40
    assert "systemctl" not in (state / "log").read_text()
    assert (repo / "web" / "out" / "index.html").read_text() == "old"


@pytestmark_posix
def test_new_release_keeps_previous_hashed_chunks_for_open_tabs(tmp_path):
    repo, _state, env = _deploy_env(tmp_path)
    assert _deploy(env, "e" * 40).returncode == 0
    static = repo / "web" / "out" / "_next" / "static"
    assert (static / "chunk-old.js").exists()
    assert (static / f"chunk-{'e' * 40}.js").exists()
