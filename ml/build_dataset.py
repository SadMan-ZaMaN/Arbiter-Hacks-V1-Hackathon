"""Merge every labeled source into ONE YOLO dataset that training can read.

    python -m ml.build_dataset            # public data only (baseline), plus own photos if split
    python -m ml.build_dataset --zip      # also make ml/data/curbsight_yolo.zip for Kaggle
    python -m ml.build_dataset --exclude mendeley   # leave a public source out (for comparisons)

Sources (each is a folder with images/ and labels/ side by side):
  public:  ml/data/public/<name>/yolo/        -> 90% train, 10% val (seeded, by image)
  own:     ml/data/images + ml/data/labels    -> follows ml/data/splits.csv (train / val / test)
           only once ml/split.py has locked the split; skipped before that.
The TEST split holds only our own photos: that's the number we report.

Output (gitignored):
  ml/data/merged/images/{train,val,test}/<source>_<name>.jpg
  ml/data/merged/labels/{train,val,test}/<source>_<name>.txt
  ml/data/merged/data.yaml       class names in app/classes.py order
  ml/data/merged/sources.csv     where every image came from, its license, its split
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

from app.classes import CLASSES

SPLITS = ("train", "val", "test")


def public_split(stems: list[str], val_frac: float, seed: int = 0) -> dict[str, str]:
    """Stem -> 'train' or 'val'. Sorted first so the result never depends on folder order."""
    stems = sorted(stems)
    shuffled = stems[:]
    random.Random(seed).shuffle(shuffled)
    n_val = round(len(stems) * val_frac)
    val = set(shuffled[:n_val])
    return {s: ("val" if s in val else "train") for s in stems}


def read_own_split(path: Path) -> dict[str, str]:
    """Image stem -> split, from ml/split.py's locked splits.csv."""
    with path.open(encoding="utf-8") as f:
        return {Path(r["image"]).stem: r["split"] for r in csv.DictReader(f)}


def read_licenses(src: Path) -> dict[str, list[str]]:
    """Image stem -> [dataset, license] from a source's sources.csv (if it has one)."""
    p = src / "sources.csv"
    if not p.exists():
        return {}
    with p.open(encoding="utf-8") as f:
        return {Path(r["image"]).stem: [r["dataset"], r["license"]] for r in csv.DictReader(f)}


def copy_source(name: str, img_dir: Path, lbl_dir: Path, split_of: dict[str, str], out: Path,
                licenses: dict[str, list[str]]) -> list[list[str]]:
    """Copy images + labels of one source into out/{images,labels}/<split>/. Returns sources.csv rows."""
    rows = []
    for img in sorted(img_dir.glob("*.jpg")):
        split = split_of.get(img.stem)
        lbl = lbl_dir / f"{img.stem}.txt"
        if split is None or not lbl.exists():
            continue
        new = f"{name}_{img.stem}" if not img.stem.startswith(f"{name}_") else img.stem
        shutil.copyfile(img, out / "images" / split / f"{new}.jpg")
        shutil.copyfile(lbl, out / "labels" / split / f"{new}.txt")
        rows.append([f"{new}.jpg", split, *licenses.get(img.stem, [name, "own photo"])])
    return rows


def write_data_yaml(out: Path, has_test: bool) -> Path:
    cfg = {"path": ".", "train": "images/train", "val": "images/val",
           "names": {i: c for i, c in enumerate(CLASSES)}}
    if has_test:
        cfg["test"] = "images/test"
    p = out / "data.yaml"
    p.write_text("# Written by ml/build_dataset.py. On Kaggle, set `path` to the dataset folder.\n"
                 + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--public", type=Path, default=Path("ml/data/public"))
    parser.add_argument("--own-images", type=Path, default=Path("ml/data/images"))
    parser.add_argument("--own-labels", type=Path, default=Path("ml/data/labels"))
    parser.add_argument("--own-split", type=Path, default=Path("ml/data/splits.csv"))
    parser.add_argument("--out", type=Path, default=Path("ml/data/merged"))
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--zip", action="store_true", help="also write <out>/../curbsight_yolo.zip")
    parser.add_argument("--exclude", action="append", default=[], metavar="SOURCE",
                        help="skip ml/data/public/SOURCE (repeatable), e.g. --exclude mendeley")
    args = parser.parse_args(argv)

    if args.out.exists():
        shutil.rmtree(args.out)      # always rebuilt from scratch: no stale files
    for kind in ("images", "labels"):
        for split in SPLITS:
            (args.out / kind / split).mkdir(parents=True, exist_ok=True)

    rows: list[list[str]] = []
    for src in sorted(p for p in args.public.glob("*/yolo") if (p / "images").is_dir()):
        name = src.parent.name
        if name in args.exclude:
            print(f"Skipping {name} (--exclude)")
            continue
        stems = [p.stem for p in (src / "images").glob("*.jpg")]
        rows += copy_source(name, src / "images", src / "labels", public_split(stems, args.val_frac),
                            args.out, read_licenses(src))

    has_own = args.own_split.exists()
    if has_own:
        rows += copy_source("own", args.own_images, args.own_labels, read_own_split(args.own_split),
                            args.out, {})
    else:
        print(f"NOTE: {args.own_split} not found: building PUBLIC DATA ONLY (fine for the baseline).")

    with (args.out / "sources.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "split", "dataset", "license"])
        w.writerows(rows)
    has_test = any(r[1] == "test" for r in rows)
    write_data_yaml(args.out, has_test)

    print(f"\n{'split':<6} {'images':>7}   " + " ".join(f"{c[:8]:>8}" for c in CLASSES))
    for split in SPLITS:
        boxes = Counter()
        files = list((args.out / "labels" / split).glob("*.txt"))
        for p in files:
            boxes.update(int(line.split()[0]) for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
        print(f"{split:<6} {len(files):>7}   " + " ".join(f"{boxes[i]:>8}" for i in range(len(CLASSES))))
    print("\nby source:", dict(Counter(r[2] for r in rows)))

    if args.zip:
        archive = shutil.make_archive(str(args.out.parent / "curbsight_yolo"), "zip", root_dir=args.out)
        print(f"Zip for Kaggle: {archive} ({Path(archive).stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
