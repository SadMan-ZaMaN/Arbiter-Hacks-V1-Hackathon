"""Group our own photos into scenes and put whole scenes into train / val / test.

Why scenes: the 4 shots of one arrangement are near-copies. If one lands in train and
another in test, the model has "seen the answer" and the test score is too good (leakage).
So we split by scene, never by single photo.

How a photo's scene is found (most trusted first):
  1. a folder named like s07 or scene07 in its path (ml/data/raw/recycling/s07/...)
  2. otherwise: same phone, and taken within --gap seconds of the previous photo
Photos with no capture time can't be grouped safely, so they always go to train.

Run AFTER labeling: it needs one YOLO .txt per image (an empty file = nothing to label).
    python -m ml.split --dry-run   # print the scenes and the proposed split, write nothing
    python -m ml.split             # write ml/data/splits.csv (then it's locked)
The test set is locked: once splits.csv exists this refuses to overwrite it, because
choosing a test set after seeing results is a quiet way to cheat yourself.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from app.classes import CLASSES

SCENE_FOLDER = re.compile(r"^(s|scene)[-_ ]?\d+$", re.IGNORECASE)


@dataclass
class Scene:
    id: str
    images: list[str] = field(default_factory=list)
    untimed: bool = False   # no capture time: grouping is a guess, so never use for test


def load_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def group_scenes(rows: list[dict], gap_s: float = 120) -> list[Scene]:
    """Turn manifest rows into scenes (see module docstring for the rules)."""
    scenes: dict[str, Scene] = {}
    timed = []
    for r in rows:
        folder = r.get("subfolder", "")
        if folder and SCENE_FOLDER.match(folder.split("/")[-1]):
            key = f"{r['bin_type']}/{folder}"
            scenes.setdefault(key, Scene(key)).images.append(r["image"])
        elif r.get("taken_at"):
            timed.append(r)
        else:
            scenes[f"untimed/{r['image']}"] = Scene(f"untimed/{r['image']}", [r["image"]], untimed=True)

    timed.sort(key=lambda r: (r.get("camera", ""), r["taken_at"]))
    current, prev, n = None, None, 0
    for r in timed:
        t = datetime.fromisoformat(r["taken_at"])
        new = (prev is None or r.get("camera", "") != prev.get("camera", "")
               or (t - datetime.fromisoformat(prev["taken_at"])).total_seconds() > gap_s)
        if new:
            n += 1
            current = Scene(f"t{n:03d}")
            scenes[current.id] = current
        current.images.append(r["image"])
        prev = r
    return list(scenes.values())


def read_label_classes(labels_dir: Path, images: list[str]) -> dict[str, Counter]:
    """Box counts per class for each image. A missing label file is an error, not 'clean'."""
    out, missing = {}, []
    for img in images:
        p = labels_dir / (Path(img).stem + ".txt")
        if not p.exists():
            missing.append(img)
            continue
        out[img] = Counter(int(line.split()[0]) for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    if missing:
        raise FileNotFoundError(f"{len(missing)} images have no label file in {labels_dir} "
                                f"(label them first; an empty .txt means 'nothing to label'): {missing[:5]}")
    return out


def assign(scenes: list[Scene], boxes: dict[str, Counter], test_frac: float = 0.5, val_frac: float = 0.15,
           min_test_scenes: int = 2, seed: int = 0) -> dict[str, str]:
    """Scene id -> 'train' | 'val' | 'test'. Deterministic for a given seed."""
    total = sum(len(s.images) for s in scenes)
    has = {s.id: {c for img in s.images for c in boxes[img]} for s in scenes}
    order = [s for s in scenes if not s.untimed]
    random.Random(seed).shuffle(order)
    split: dict[str, str] = {}
    size = Counter()

    def put(s: Scene, name: str) -> None:
        split[s.id] = name
        size[name] += len(s.images)

    # 1. every class in test at least min_test_scenes times, rarest class first,
    #    always leaving at least one scene with that class for training
    for c in sorted(range(len(CLASSES)), key=lambda c: sum(c in has[s.id] for s in order)):
        in_test = sum(1 for s in order if split.get(s.id) == "test" and c in has[s.id])
        free = [s for s in order if s.id not in split and c in has[s.id]]
        while in_test < min_test_scenes and len(free) > 1:
            put(free.pop(0), "test")
            in_test += 1
    # 2. a clean scene in test (false-alarm check), if there are at least two
    clean = [s for s in order if not has[s.id]]
    if len(clean) >= 2 and not any(split.get(s.id) == "test" for s in clean):
        put(next(s for s in clean if s.id not in split), "test")
    # 3. fill test, then val, from what's left
    for name, frac in (("test", test_frac), ("val", val_frac)):
        for s in order:
            if size[name] >= frac * total:
                break
            if s.id not in split:
                put(s, name)
    # 4. everything else trains (including all untimed photos)
    for s in scenes:
        split.setdefault(s.id, "train")
    return split


def summary(scenes: list[Scene], split: dict[str, str], boxes: dict[str, Counter]) -> str:
    lines = [f"{'split':<6} {'scenes':>6} {'images':>6}   " + " ".join(f"{c[:8]:>8}" for c in CLASSES)]
    for name in ("train", "val", "test"):
        ss = [s for s in scenes if split[s.id] == name]
        per = Counter()
        for s in ss:
            for img in s.images:
                per.update(boxes[img])
        lines.append(f"{name:<6} {len(ss):>6} {sum(len(s.images) for s in ss):>6}   "
                     + " ".join(f"{per[i]:>8}" for i in range(len(CLASSES))))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=Path("ml/data/images/manifest.csv"))
    parser.add_argument("--labels", type=Path, default=Path("ml/data/labels"))
    parser.add_argument("--out", type=Path, default=Path("ml/data/splits.csv"))
    parser.add_argument("--gap", type=float, default=120, help="seconds between photos that start a new scene")
    parser.add_argument("--test-frac", type=float, default=0.5)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="overwrite a locked splits.csv (think twice)")
    args = parser.parse_args(argv)

    if args.out.exists() and not args.dry_run and not args.force:
        print(f"{args.out} already exists: the test set is locked. Use --dry-run to look, --force to redo.")
        return 1

    rows = load_manifest(args.manifest)
    scenes = group_scenes(rows, args.gap)
    boxes = read_label_classes(args.labels, [r["image"] for r in rows])
    split = assign(scenes, boxes, args.test_frac, args.val_frac, seed=args.seed)

    sizes = Counter(len(s.images) for s in scenes if not s.untimed)
    print(f"{len(scenes)} scenes from {len(rows)} photos. Photos per scene: "
          + ", ".join(f"{n} photos x{k}" for n, k in sorted(sizes.items())))
    odd = [s for s in scenes if not s.untimed and len(s.images) != 4]
    if odd:
        print(f"CHECK: {len(odd)} scenes don't have 4 photos (two scenes merged, or one split?). "
              "Fix by putting photos in s01, s02... folders and re-running ingest.")
    untimed = sum(1 for s in scenes if s.untimed)
    if untimed:
        print(f"NOTE: {untimed} photos have no capture time; they all go to train.")
    print()
    print(summary(scenes, split, boxes))
    missing = [c for i, c in enumerate(CLASSES)
               if not any(split[s.id] == "test" and any(boxes[img][i] for img in s.images) for s in scenes)]
    if missing:
        print(f"\nWARNING: no test photos for {missing}. Shoot more scenes with them before locking.")

    if args.dry_run:
        print("\n(dry run: nothing written)")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "scene", "split"])
        for s in sorted(scenes, key=lambda s: s.id):
            for img in sorted(s.images):
                w.writerow([img, s.id, split[s.id]])
    print(f"\nWrote {args.out}. The test set is now locked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
