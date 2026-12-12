"""Tests for merging labeled sources into one YOLO dataset (ml/build_dataset.py)."""

import csv

import yaml

from app.classes import CLASSES
from ml.build_dataset import main, public_split


def make_source(folder, stems, line="0 0.5 0.5 0.2 0.2"):
    (folder / "images").mkdir(parents=True)
    (folder / "labels").mkdir(parents=True)
    for s in stems:
        (folder / "images" / f"{s}.jpg").write_bytes(b"jpg")
        (folder / "labels" / f"{s}.txt").write_text(line + "\n", encoding="utf-8")


def test_public_split_is_reproducible_and_sized():
    stems = [f"img{i}" for i in range(100)]
    a = public_split(stems, 0.1, seed=0)
    assert a == public_split(list(reversed(stems)), 0.1, seed=0)   # folder order doesn't matter
    assert sum(v == "val" for v in a.values()) == 10


def run(tmp_path, with_own):
    make_source(tmp_path / "public" / "taco" / "yolo", [f"taco_{i:04d}" for i in range(20)])
    args = ["--public", str(tmp_path / "public"), "--out", str(tmp_path / "merged"),
            "--own-images", str(tmp_path / "own" / "images"), "--own-labels", str(tmp_path / "own" / "labels"),
            "--own-split", str(tmp_path / "own" / "splits.csv")]
    if with_own:
        own = tmp_path / "own"
        (own / "images").mkdir(parents=True)
        (own / "labels").mkdir(parents=True)
        with (own / "splits.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image", "scene", "split"])
            for name, split in [("recycling_a", "train"), ("recycling_b", "test"), ("organics_c", "val")]:
                (own / "images" / f"{name}.jpg").write_bytes(b"jpg")
                (own / "labels" / f"{name}.txt").write_text("", encoding="utf-8")
                w.writerow([f"{name}.jpg", "t001", split])
    assert main(args) == 0
    return tmp_path / "merged"


def test_public_only_build_has_no_test_split(tmp_path):
    out = run(tmp_path, with_own=False)
    cfg = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert "test" not in cfg
    assert list(cfg["names"].values()) == list(CLASSES)          # ids in our fixed order
    assert len(list((out / "images" / "train").glob("*.jpg"))) == 18
    assert len(list((out / "images" / "val").glob("*.jpg"))) == 2
    # every image has its label file with the same name
    for img in (out / "images" / "train").glob("*.jpg"):
        assert (out / "labels" / "train" / f"{img.stem}.txt").exists()


def test_own_photos_follow_the_locked_split_and_alone_make_test(tmp_path):
    out = run(tmp_path, with_own=True)
    assert yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))["test"] == "images/test"
    test_imgs = sorted(p.name for p in (out / "images" / "test").glob("*.jpg"))
    assert test_imgs == ["own_recycling_b.jpg"]                  # only our own photos are tested
    assert (out / "images" / "val" / "own_organics_c.jpg").exists()
    assert (out / "labels" / "test" / "own_recycling_b.txt").read_text(encoding="utf-8") == ""  # clean image kept


def test_exclude_leaves_a_public_source_out(tmp_path):
    make_source(tmp_path / "public" / "taco" / "yolo", ["taco_0001", "taco_0002"])
    make_source(tmp_path / "public" / "mendeley" / "yolo", ["mendeley_000001"])
    out = tmp_path / "merged"
    assert main(["--public", str(tmp_path / "public"), "--out", str(out), "--own-split", str(tmp_path / "none.csv"),
                 "--exclude", "mendeley"]) == 0
    names = [p.name for p in out.glob("images/*/*.jpg")]
    assert sorted(names) == ["taco_0001.jpg", "taco_0002.jpg"]
