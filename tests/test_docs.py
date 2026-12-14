"""Small, durable integrity checks for the current documentation set."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
CURRENT_DOCS = [
    ROOT / "AGENTS.md",
    ROOT / "CLAUDE.md",
    ROOT / "README.md",
    ROOT / "SETUP.md",
    ROOT / "bugs.md",
    ROOT / "SECURITY.md",
    ROOT / "CONTRIBUTING.md",
    ROOT / "deploy" / "README.md",
    *sorted((ROOT / "docs").glob("*.md")),
]
MARKDOWN_LINK = re.compile(r"(?<!!)\[[^]]*]\(([^)]+)\)")


def test_local_markdown_links_resolve():
    missing: list[str] = []
    for document in CURRENT_DOCS:
        text = document.read_text(encoding="utf-8")
        for raw_target in MARKDOWN_LINK.findall(text):
            target = raw_target.strip().strip("<>").split("#", 1)[0]
            if not target or "://" in target or target.startswith(("mailto:", "#")):
                continue
            linked = (document.parent / unquote(target)).resolve()
            if not linked.exists():
                missing.append(f"{document.relative_to(ROOT)} -> {target}")
    assert missing == []


def test_agent_entrypoints_are_mirrors_after_their_headers():
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8").splitlines()
    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8").splitlines()
    assert agents[4:] == claude[4:]


def _first(pattern: str, text: str) -> str:
    match = re.search(pattern, text)
    assert match, pattern
    return match.group(1)


def test_readme_status_matches_tracker_release_state():
    """The two most drift-prone facts (#174): the deployed commit and model."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    tracker = (ROOT / "docs" / "Tracker.md").read_text(encoding="utf-8")
    status = _first(r"(> \*\*Status .*)", readme)
    deployed = _first(r"verified checkout `([0-9a-f]{40})`", tracker)
    assert deployed.startswith(_first(r"live on Oracle at `([0-9a-f]{7,40})`", status))
    model = _first(r"Production segmentation model: `(a4-roadseg-[\w.]+)`", tracker)
    assert _first(r"segmentation model `(a4-roadseg-[\w.]+)`", status) == model


def test_model_card_matches_the_pinned_checkpoint():
    card = (ROOT / "docs" / "ModelCard.md").read_text(encoding="utf-8")
    modal_app = (ROOT / "deploy" / "modal_app.py").read_text(encoding="utf-8")
    pinned = _first(r'MODEL_SHA256\s*=\s*"([0-9a-f]{64})"', modal_app)
    assert pinned in card
