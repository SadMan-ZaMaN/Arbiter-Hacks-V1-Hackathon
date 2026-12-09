"""Turn a COCO-format dataset (like TACO) into YOLO labels for our 9 classes.

COCO keeps every box of every image in one big JSON file, in pixels:
    {"bbox": [x_left, y_top, width, height], "category_id": 36, "image_id": 12}
YOLO wants one small text file per image, one line per box, all numbers 0..1:
    <class id> <x_center> <y_center> <width> <height>

ml/class_map.yaml says what each dataset category becomes: one of our classes,
background (box dropped), or drop_image (whole image skipped).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from app.classes import CLASSES


@dataclass
class Mapping:
    to_class: dict[str, str]   # dataset category name -> our class name
    background: set[str]
    drop_image: set[str]
    meta: dict = field(default_factory=dict)  # source, license, citation
    exclude_images: set[str] = field(default_factory=set)  # file names / ids skipped on purpose


def load_mapping(dataset: str, categories: list[str], path: Path = Path("ml/class_map.yaml")) -> Mapping:
    """Read one dataset's mapping and check it covers every category exactly once."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))[dataset]
    unknown_classes = set(cfg["classes"]) - set(CLASSES)
    if unknown_classes:
        raise ValueError(f"{path}: not one of our classes: {sorted(unknown_classes)}")

    placed: dict[str, str] = {}
    problems = []

    def place(name: str, where: str) -> None:
        if name in placed:
            problems.append(f"'{name}' is listed twice ({placed[name]} and {where})")
        placed[name] = where

    to_class = {}
    for ours, theirs in cfg["classes"].items():
        for name in theirs or []:
            place(name, ours)
            to_class[name] = ours
    for name in cfg.get("background") or []:
        place(name, "background")
    for name in cfg.get("drop_image") or []:
        place(name, "drop_image")

    missing = sorted(set(categories) - set(placed))
    extra = sorted(set(placed) - set(categories))
    if missing:
        problems.append(f"categories not mapped anywhere: {missing}")
    if extra:
        problems.append(f"names in the map that the dataset doesn't have (typo?): {extra}")
    if problems:
        raise ValueError(f"{path} [{dataset}]:\n  " + "\n  ".join(problems))

    meta = {k: cfg[k] for k in ("source", "license", "license_url", "citation") if k in cfg}
    return Mapping(to_class, set(cfg.get("background") or []), set(cfg.get("drop_image") or []), meta,
                   {str(x) for x in cfg.get("exclude_images") or []})


def coco_to_yolo_box(bbox: list[float], img_w: int, img_h: int) -> tuple[float, float, float, float] | None:
    """[x_left, y_top, w, h] in pixels -> (x_center, y_center, w, h) as fractions, clipped to the image.

    Returns None for a box with no area left after clipping.
    """
    x, y, w, h = bbox
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(img_w), x + w), min(float(img_h), y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    return ((x0 + x1) / 2 / img_w, (y0 + y1) / 2 / img_h, (x1 - x0) / img_w, (y1 - y0) / img_h)


@dataclass
class ImageLabels:
    image_id: int
    lines: list[str]   # YOLO label lines (empty list = background-only image)


def build_labels(coco: dict, mapping: Mapping) -> tuple[list[ImageLabels], dict[str, int]]:
    """YOLO label lines for every usable image, plus counts of what happened."""
    cat_name = {c["id"]: c["name"] for c in coco["categories"]}
    anns: dict[int, list[dict]] = {}
    for a in coco["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)

    out, stats = [], {"images_dropped": 0, "images_excluded": 0, "boxes_kept": 0, "boxes_background": 0,
                      "boxes_degenerate": 0}
    for img in coco["images"]:
        if str(img.get("file_name")) in mapping.exclude_images:
            stats["images_excluded"] += 1
            continue
        names = [cat_name[a["category_id"]] for a in anns.get(img["id"], [])]
        if any(n in mapping.drop_image for n in names):
            stats["images_dropped"] += 1
            continue
        lines = []
        for a in anns.get(img["id"], []):
            ours = mapping.to_class.get(cat_name[a["category_id"]])
            if ours is None:
                stats["boxes_background"] += 1
                continue
            box = coco_to_yolo_box(a["bbox"], img["width"], img["height"])
            if box is None:
                stats["boxes_degenerate"] += 1
                continue
            lines.append(f"{CLASSES.index(ours)} " + " ".join(f"{v:.6f}" for v in box))
            stats["boxes_kept"] += 1
        out.append(ImageLabels(img["id"], lines))
    return out, stats


def cap_background(items: list[ImageLabels], max_frac: float, seed: int = 0) -> list[ImageLabels]:
    """Keep every labeled image, and background-only images up to max_frac of the result.

    A few empty images teach "a can is not contamination"; too many drown out the classes.
    """
    labeled = [i for i in items if i.lines]
    empty = [i for i in items if not i.lines]
    room = int(max_frac / (1 - max_frac) * len(labeled)) if max_frac < 1 else len(empty)
    random.Random(seed).shuffle(empty)
    kept = labeled + empty[:room]
    return sorted(kept, key=lambda i: i.image_id)
