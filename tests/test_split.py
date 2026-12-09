"""Tests for grouping photos into scenes and splitting by scene (ml/split.py)."""

import csv
from collections import Counter
from datetime import datetime, timedelta

import pytest

from app.classes import CLASSES
from ml.split import assign, group_scenes, main, read_label_classes

T0 = datetime(2026, 12, 9, 10, 0, 0)


def row(name, seconds=None, camera="samsung A54", subfolder="", bin_type="recycling"):
    taken = (T0 + timedelta(seconds=seconds)).isoformat() if seconds is not None else ""
    return {"image": name, "bin_type": bin_type, "taken_at": taken, "camera": camera, "subfolder": subfolder}


def by_image(scenes):
    return {img: s.id for s in scenes for img in s.images}


def test_photos_close_in_time_share_a_scene():
    rows = [row("a", 0), row("b", 20), row("c", 45), row("d", 70),   # one scene: 4 quick shots
            row("e", 400)]                                           # 5+ minutes later: new scene
    sc = by_image(group_scenes(rows, gap_s=120))
    assert sc["a"] == sc["b"] == sc["c"] == sc["d"] != sc["e"]


def test_different_phones_never_share_a_scene():
    rows = [row("a", 0, camera="samsung A54"), row("b", 5, camera="iPhone 13")]
    sc = by_image(group_scenes(rows))
    assert sc["a"] != sc["b"]


def test_scene_folders_beat_capture_times():
    rows = [row("a", 0, subfolder="s07"), row("b", 5, subfolder="s08"),      # close in time, different folders
            row("c", 0, subfolder="me/s09"), row("d", 9000, subfolder="me/s09")]  # far apart, same folder
    sc = by_image(group_scenes(rows))
    assert sc["a"] != sc["b"]
    assert sc["c"] == sc["d"]


def test_untimed_photos_are_alone_and_always_train():
    rows = [row("a", None), row("b", None)]
    scenes = group_scenes(rows)
    assert len(scenes) == 2 and all(s.untimed for s in scenes)
    boxes = {"a": Counter({0: 1}), "b": Counter()}
    assert set(assign(scenes, boxes).values()) == {"train"}


def many_scenes():
    """24 scenes of 4 photos, each class in 5 scenes, plus 3 clean scenes."""
    rows, boxes, k = [], {}, 0
    for s in range(24):
        cls = [c for c in range(len(CLASSES)) if (s * 2 + c) % 9 < 2] if s < 21 else []
        for shot in range(4):
            name = f"img{k}"
            rows.append(row(name, s * 600 + shot * 15))
            boxes[name] = Counter(cls)
            k += 1
    return rows, boxes


def test_scenes_are_never_split_and_every_class_is_tested():
    rows, boxes = many_scenes()
    scenes = group_scenes(rows)
    split = assign(scenes, boxes, min_test_scenes=2)
    for s in scenes:    # all photos of a scene share one split (no leakage)
        assert len({split[s.id]}) == 1
    for c in range(len(CLASSES)):
        tested = [s for s in scenes if split[s.id] == "test" and any(boxes[i][c] for i in s.images)]
        trained = [s for s in scenes if split[s.id] != "test" and any(boxes[i][c] for i in s.images)]
        assert len(tested) >= 2, CLASSES[c]
        assert trained, f"{CLASSES[c]} must keep at least one scene outside test"
    assert any(split[s.id] == "test" and not any(boxes[i] for i in s.images) for s in scenes)  # a clean scene


def test_split_is_reproducible():
    rows, boxes = many_scenes()
    scenes = group_scenes(rows)
    assert assign(scenes, boxes, seed=3) == assign(scenes, boxes, seed=3)


def test_missing_label_file_is_an_error(tmp_path):
    (tmp_path / "a.txt").write_text("", encoding="utf-8")     # empty = clean, fine
    with pytest.raises(FileNotFoundError, match="no label file"):
        read_label_classes(tmp_path, ["a.jpg", "b.jpg"])


def test_written_split_is_locked(tmp_path):
    rows, boxes = many_scenes()
    manifest, labels, out = tmp_path / "manifest.csv", tmp_path / "labels", tmp_path / "splits.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    labels.mkdir()
    for name, cnt in boxes.items():
        (labels / f"{name}.txt").write_text("".join(f"{c} 0.5 0.5 0.1 0.1\n" for c in cnt.elements()), encoding="utf-8")
    common = ["--manifest", str(manifest), "--labels", str(labels), "--out", str(out)]
    assert main(common) == 0 and out.exists()
    first = out.read_text(encoding="utf-8")
    assert main(common) == 1                       # second run refuses: test set is locked
    assert out.read_text(encoding="utf-8") == first
