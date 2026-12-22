"""The road-check line file and the reading of Codex's answers."""
import json

import numpy as np

from src.pipeline.p1_segment import road_check_codex as rc


def test_lines_are_numbered_held_out_chips():
    chips = json.loads(rc.LINES.read_text(encoding="utf-8"))["chips"]
    held = json.loads((rc.ROOT / "data/sample/spacenet_mumbai_heldout_chips.json").read_text())["test_chips"]
    assert len(chips) == 40 and set(chips) <= {c.removeprefix("mumbai_") for c in held}
    for lines in chips.values():
        numbers = sorted(line["n"] for line in lines if "n" in line)
        assert numbers == list(range(len(numbers)))


def test_incomplete_or_repeated_answers_are_rejected(tmp_path):
    answer = tmp_path / "a.json"

    def marks(*lines):
        answer.write_text(json.dumps({"marks": [{"line": n, "mark": "road"} for n in lines]}))
        return rc.read_marks(answer, [0, 1])

    assert marks(1, 0) == {"0": "road", "1": "road"}
    assert marks(0) is None
    assert marks(0, 1, 1) is None


def test_draw_marks_only_the_lines_image():
    photo, drawn = rc.draw(np.zeros((1300, 1300, 3), np.uint8), [{"p": [[10, 10], [200, 10]], "n": 0}])
    assert photo.shape == drawn.shape == (1560, 1560, 3)
    assert not photo.any() and drawn[20, 100].tolist() == [255, 230, 0]
