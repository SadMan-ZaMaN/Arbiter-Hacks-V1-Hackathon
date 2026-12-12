"""Convert the Mendeley synthetic outdoor-waste set (CC BY 4.0) to YOLO labels for our classes.

Download the zip yourself (about 2 GB, put it on a drive with room), then:
    python -m ml.get_mendeley --zip "C:/path/to/synthetic_waste.zip"

    Zip:  https://data.mendeley.com/public-api/zip/2x69gjbcz6/download/2
    Page: https://data.mendeley.com/datasets/2x69gjbcz6/2

The zip is read in place, never unpacked. This dataset is already in YOLO format, so
there is no box conversion: only the class ids change. Its published class names do NOT
match its labels (see the mendeley section of ml/class_map.yaml), so ID_NAMES below
names each id by what its crops really show.

What we keep: images whose boxes are all rope, cloth, glass or plain background
(masks, cigarettes, cans), up to --max-images, plus a few background-only images.
Rebuilt from scratch on every run (the zip is local, so that is cheap).

Output (gitignored):
    ml/data/public/mendeley/yolo/images/mendeley_000123.jpg
    ml/data/public/mendeley/yolo/labels/mendeley_000123.txt
    ml/data/public/mendeley/yolo/sources.csv
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from app.classes import CLASSES
from ml.coco2yolo import ImageLabels, Mapping, cap_background, coco_to_yolo_box, load_mapping

# What each label id really shows (checked by eye on crops). Order = id.
ID_NAMES = [
    "white film or tissue",   # 0
    "mixed packaging",        # 1
    "masks and gloves",       # 2
    "rope and string",        # 3
    "paper and tissue",       # 4
    "cigarettes",             # 5
    "cans",                   # 6
    "glass bottles",          # 7
    "food and leaves",        # 8
    "cloth",                  # 9
]


def remap_lines(text: str, mapping: Mapping) -> list[str] | None:
    """Their YOLO label text -> our YOLO lines. None means skip the whole image (drop_image).

    Background boxes are left out; boxes are clipped to the image; empty boxes are dropped.
    """
    rows = [line.split() for line in text.splitlines() if line.strip()]
    names = []
    for parts in rows:
        if len(parts) != 5 or not parts[0].isdigit() or int(parts[0]) >= len(ID_NAMES):
            raise ValueError(f"bad label line: {' '.join(parts)!r}")
        names.append(ID_NAMES[int(parts[0])])
    if any(n in mapping.drop_image for n in names):
        return None

    out = []
    for name, parts in zip(names, rows):
        ours = mapping.to_class.get(name)
        if ours is None:
            continue   # background: the object stays in the photo, unlabeled on purpose
        cx, cy, w, h = (float(v) for v in parts[1:])
        # Reuse the COCO helper on a 1x1 "image": centre -> corner, then clip to 0..1.
        box = coco_to_yolo_box([cx - w / 2, cy - h / 2, w, h], 1, 1)
        if box is None:
            continue
        out.append(f"{CLASSES.index(ours)} " + " ".join(f"{v:.6f}" for v in box))
    return out


def label_files(z: zipfile.ZipFile) -> list[str]:
    """Paths of the main labels/*.txt files. The zip also holds a split/ copy: skip it."""
    found = []
    for name in z.namelist():
        p = PurePosixPath(name)
        if p.suffix == ".txt" and p.parent.name == "labels" and "split" not in p.parts:
            found.append(name)
    return sorted(found)


def image_for(label_name: str) -> str:
    p = PurePosixPath(label_name)
    return str(p.parent.parent / "images" / f"{p.stem}.jpg")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, required=True, help="the downloaded Mendeley zip")
    parser.add_argument("--root", type=Path, default=Path("ml/data/public/mendeley"))
    parser.add_argument("--max-images", type=int, default=1500,
                        help="most labeled images to keep (default 1500); synthetic data should not swamp real photos")
    parser.add_argument("--max-background", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    mapping = load_mapping("mendeley", ID_NAMES)
    z = zipfile.ZipFile(args.zip)
    labels = label_files(z)
    if not labels:
        raise SystemExit(f"{args.zip}: no labels/*.txt inside. Is this the right zip?")

    items, source_of, dropped = [], {}, 0
    for n, name in enumerate(labels):
        lines = remap_lines(z.read(name).decode("utf-8"), mapping)
        if lines is None:
            dropped += 1
            continue
        items.append(ImageLabels(n, lines))
        source_of[n] = name

    labeled = [i for i in items if i.lines]
    empty = [i for i in items if not i.lines]
    random.Random(args.seed).shuffle(labeled)
    items = cap_background(labeled[:args.max_images] + empty, args.max_background, args.seed)

    out = args.root / "yolo"
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir(parents=True)

    rows = []
    for item in items:
        label_name = source_of[item.image_id]
        stem = PurePosixPath(label_name).stem                     # syn_000123
        new = f"mendeley_{stem.removeprefix('syn_')}"            # mendeley_000123
        (out / "images" / f"{new}.jpg").write_bytes(z.read(image_for(label_name)))
        (out / "labels" / f"{new}.txt").write_text("\n".join(item.lines) + ("\n" if item.lines else ""),
                                                   encoding="utf-8")
        rows.append([f"{new}.jpg", "Mendeley synthetic outdoor waste", f"{stem}.jpg", mapping.meta["source"],
                     mapping.meta["license"], mapping.meta["license_url"]])

    with (out / "sources.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "dataset", "original_file", "url", "license", "license_url"])
        w.writerows(sorted(rows))

    boxes = Counter(CLASSES[int(line.split()[0])] for item in items for line in item.lines)
    print(f"Read {len(labels)} label files: {dropped} skipped (drop_image), {len(labeled)} with our classes, "
          f"{len(empty)} background-only.")
    print(f"Wrote {len(items)} images -> {out / 'images'} "
          f"({sum(1 for i in items if not i.lines)} background-only)")
    for c in CLASSES:
        print(f"  {c:<16} {boxes.get(c, 0):>5} boxes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
