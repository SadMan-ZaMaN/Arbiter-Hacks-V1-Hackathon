"""Tests for the Mendeley converter (ml/get_mendeley.py). Uses a tiny fake zip, no download."""

import csv
import zipfile

import pytest

from app.classes import CLASSES
from ml.coco2yolo import Mapping, load_mapping
from ml.get_mendeley import ID_NAMES, main, remap_lines

TOY = Mapping(
    to_class={"rope and string": "tangler", "cloth": "textile", "glass bottles": "glass"},
    background={"cans", "cigarettes", "masks and gloves"},
    drop_image={"white film or tissue", "mixed packaging", "paper and tissue", "food and leaves"},
)


def test_their_id_becomes_our_class_and_background_is_left_out():
    lines = remap_lines("3 0.5 0.5 0.2 0.2\n6 0.1 0.1 0.1 0.1\n", TOY)   # rope + a can
    assert lines == [f"{CLASSES.index('tangler')} 0.500000 0.500000 0.200000 0.200000"]


def test_one_ambiguous_box_skips_the_whole_image():
    assert remap_lines("7 0.5 0.5 0.2 0.2\n8 0.2 0.2 0.1 0.1\n", TOY) is None   # glass + food/leaves


def test_box_hanging_off_the_edge_is_clipped():
    (line,) = remap_lines("9 0.98 0.5 0.1 0.1\n", TOY)
    cls, cx, cy, w, h = line.split()
    assert int(cls) == CLASSES.index("textile")
    assert float(cx) + float(w) / 2 == pytest.approx(1.0)
    assert float(w) == pytest.approx(0.07)


def test_background_only_image_gives_empty_list_not_none():
    assert remap_lines("6 0.5 0.5 0.2 0.2\n", TOY) == []


@pytest.mark.parametrize("bad", ["12 0.5 0.5 0.1 0.1", "3 0.5 0.5 0.1", "x 0.5 0.5 0.1 0.1"])
def test_bad_label_line_is_an_error(bad):
    with pytest.raises(ValueError):
        remap_lines(bad, TOY)


def test_real_class_map_names_every_id():
    m = load_mapping("mendeley", ID_NAMES)
    assert set(m.to_class.values()) == {"tangler", "textile", "glass"}


def test_main_on_a_tiny_zip(tmp_path):
    top = "Some dataset/SynWasteNet/"
    files = {
        "syn_000000": "3 0.5 0.5 0.2 0.2\n",          # rope -> kept
        "syn_000001": "8 0.5 0.5 0.2 0.2\n",          # food and leaves -> skipped
        "syn_000002": "7 0.4 0.4 0.2 0.2\n6 0.8 0.8 0.1 0.1\n",   # glass + can -> kept, 1 box
    }
    zpath = tmp_path / "m.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for stem, text in files.items():
            z.writestr(f"{top}labels/{stem}.txt", text)
            z.writestr(f"{top}images/{stem}.jpg", b"fake jpeg " + stem.encode())
            z.writestr(f"{top}split/train/labels/{stem}.txt", text)   # duplicate copy: must be ignored
            z.writestr(f"{top}split/train/images/{stem}.jpg", b"dup")

    assert main(["--zip", str(zpath), "--root", str(tmp_path / "out")]) == 0
    out = tmp_path / "out" / "yolo"
    assert sorted(p.name for p in (out / "images").iterdir()) == ["mendeley_000000.jpg", "mendeley_000002.jpg"]
    assert (out / "images" / "mendeley_000002.jpg").read_bytes() == b"fake jpeg syn_000002"
    glass = (out / "labels" / "mendeley_000002.txt").read_text(encoding="utf-8").split()
    assert glass[0] == str(CLASSES.index("glass")) and len(glass) == 5
    with (out / "sources.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["original_file"] for r in rows] == ["syn_000000.jpg", "syn_000002.jpg"]
    assert {r["license"] for r in rows} == {"CC BY 4.0"}
