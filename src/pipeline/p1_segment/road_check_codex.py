"""Ask Codex to mark the candidate roads of the 40-chip road check (A52).

Draws the lines of ``data/sample/road_check_lines.json`` on the raw SpaceNet chips and asks
the Codex CLI (signed in) for one mark per numbered line. It never sees any other marks, so
its answers are an independent second opinion.

    python -m src.pipeline.p1_segment.road_check_codex --chips 2   # trial
    python -m src.pipeline.p1_segment.road_check_codex             # all; run again to resume

Answers are kept per chip under ``--out``; the combined result is ``codex_marks.json`` there.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
LINES = ROOT / "data/sample/road_check_lines.json"
CHIP_PX = 780          # frame of the stored lines
PROMPT = """You are checking road markings on a satellite photo of Mumbai, about 390 m across.
Image 1 is the plain photo. Image 2 is the same photo with candidate lines drawn on it.
Judge only the numbered yellow lines. Thin white lines are other roads, for context.
A line may be wrong: it can cross roofs, water or railway, or run beside a road already drawn.

Give every numbered line one mark, using only what the photo shows:
- road: a public road or street, or a lane you can drive through to somewhere else, clearly
  visible along most of the line.
- unclear: hidden by trees or shadow, or a lane, yard or parking area that only serves one
  building or compound.
- no: not a road there (roof, water, railway, open ground, footpath), or a duplicate beside a
  drawn road.

Do not run commands or read other files. Mark each of these line numbers exactly once: """
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["marks"],
    "properties": {"marks": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["line", "mark"],
        "properties": {"line": {"type": "integer"},
                       "mark": {"type": "string", "enum": ["road", "unclear", "no"]}}}}}}


def draw(rgb: np.ndarray, lines: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Brightened 2x photo, and the same photo with the lines and their numbers."""
    photo = cv2.resize(rgb, (CHIP_PX, CHIP_PX), interpolation=cv2.INTER_AREA)
    photo = (255 * (photo / 255.0) ** 0.75).round().astype(np.uint8)
    photo = cv2.resize(photo, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    drawn = photo.copy()
    for line in lines:
        points = (np.array(line["p"]) * 2).round().astype(np.int32)
        numbered = "n" in line
        cv2.polylines(drawn, [points], False, (255, 230, 0) if numbered else (255, 255, 255),
                      2 if numbered else 1, cv2.LINE_AA)
    for line in lines:
        if "n" not in line:
            continue
        points = np.array(line["p"]) * 2
        along = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
        x, y = (np.interp(along[-1] / 2, along, points[:, axis]) for axis in (0, 1))
        at = (int(np.clip(x - 8, 2, 1525)), int(np.clip(y + 5, 16, 1555)))
        for colour, width in (((0, 0, 0), 5), ((255, 255, 255), 1)):
            cv2.putText(drawn, str(line["n"]), at, cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, width, cv2.LINE_AA)
    return photo, drawn


def read_marks(answer: Path, numbers: list[int]) -> dict[str, str] | None:
    """Marks by line number, or None unless every number is marked exactly once."""
    marks = json.loads(answer.read_text(encoding="utf-8"))["marks"]
    if sorted(m["line"] for m in marks) != numbers:
        return None
    return {str(m["line"]): m["mark"] for m in sorted(marks, key=lambda m: m["line"])}


def main() -> None:
    from src.pipeline.p1_segment.chip_apls_eval import _read_chip
    from src.pipeline.p1_segment.raster_io import to_rgb8

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chips", type=int, help="only the first N chips")
    parser.add_argument("--out", type=Path, default=ROOT / ".tmp/road_check")
    args = parser.parse_args()
    codex = shutil.which("codex")
    if not codex:
        parser.error("Codex CLI not found: npm install -g @openai/codex, then codex login")

    chips = list(json.loads(LINES.read_text(encoding="utf-8"))["chips"].items())[: args.chips]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "schema.json").write_text(json.dumps(SCHEMA))
    result = {}
    for i, (chip, lines) in enumerate(chips, 1):
        numbers = sorted(line["n"] for line in lines if "n" in line)
        answer, tmp = out / f"{chip}.json", out / f"{chip}.tmp"
        if not answer.exists():
            print(f"{i}/{len(chips)} {chip}", flush=True)
            images = [out / f"{chip}_photo.jpg", out / f"{chip}_lines.jpg"]
            for path, image in zip(images, draw(to_rgb8(_read_chip(chip)[0]), lines)):
                path.write_bytes(cv2.imencode(".jpg", image[..., ::-1])[1].tobytes())
            tmp.unlink(missing_ok=True)
            run = subprocess.run(
                [codex, "exec", "--image", str(images[0]), "--image", str(images[1]),
                 "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral",
                 "--output-schema", str(out / "schema.json"), "-o", str(tmp), "-"],
                input=PROMPT + ", ".join(map(str, numbers)), text=True, encoding="utf-8",
                errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=out,
                check=False)
            if run.returncode or not tmp.exists():
                raise SystemExit(f"Codex stopped on {chip}; run again to resume.\n{run.stdout[-1500:]}")
            if read_marks(tmp, numbers) is None:
                print(f"  {chip}: some lines were skipped or repeated; run again to retry")
                continue
            tmp.replace(answer)
        result[chip] = read_marks(answer, numbers)
    (out / "codex_marks.json").write_text(json.dumps(result, indent=1))
    print(f"{len(result)} of {len(chips)} chips marked -> {out / 'codex_marks.json'}")


if __name__ == "__main__":
    main()
