"""Download TACO (litter photos, CC BY 4.0) and convert it to YOLO labels for our classes.

    python -m ml.get_taco                      # 640-px images only (~1,000 images, ~80 MB)
    python -m ml.get_taco --include-originals  # also the ~470 images that only exist as 11-14 MB originals

Output (gitignored):
    ml/data/public/taco/yolo/images/taco_0123.jpg
    ml/data/public/taco/yolo/labels/taco_0123.txt
    ml/data/public/taco/yolo/sources.csv     where every image came from + its license (for README credits)
Re-running skips images already downloaded.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from app.classes import CLASSES
from ml.coco2yolo import build_labels, cap_background, load_mapping

ANNOTATIONS_URL = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"
HEADERS = {"User-Agent": "curbsight-dataset-fetch/0.1"}


def fetch(url: str, timeout: int = 60, tries: int = 3) -> bytes:
    last: Exception | None = None
    for _ in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout) as r:
                return r.read()
        except Exception as e:  # network hiccup: try again
            last = e
    raise RuntimeError(f"{url}: {last}")


def save_image(data: bytes, dest: Path, max_side: int) -> None:
    """Save as a JPEG no larger than max_side, without metadata. Small files are kept byte-for-byte."""
    img = Image.open(io.BytesIO(data))
    if max(img.size) <= max_side and img.format == "JPEG":
        dest.write_bytes(data)
        return
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    img.save(dest, "JPEG", quality=90)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("ml/data/public/taco"))
    parser.add_argument("--max-background", type=float, default=0.10,
                        help="largest share of images with nothing to label (default 0.10)")
    parser.add_argument("--include-originals", action="store_true",
                        help="also download images that have no 640-px version (~5.6 GB)")
    parser.add_argument("--max-side", type=int, default=1600)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    ann_path = args.root / "annotations.json"
    if not ann_path.exists():
        args.root.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {ANNOTATIONS_URL}")
        ann_path.write_bytes(fetch(ANNOTATIONS_URL))
    coco = json.loads(ann_path.read_text(encoding="utf-8"))
    mapping = load_mapping("taco", [c["name"] for c in coco["categories"]])

    items, stats = build_labels(coco, mapping)
    by_id = {im["id"]: im for im in coco["images"]}
    if not args.include_originals:
        no_thumb = [i for i in items if not by_id[i.image_id].get("flickr_640_url")]
        items = [i for i in items if by_id[i.image_id].get("flickr_640_url")]
        stats["skipped_no_640px_version"] = len(no_thumb)
    items = cap_background(items, args.max_background)

    img_dir, lbl_dir = args.root / "yolo" / "images", args.root / "yolo" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    def get(item):
        im = by_id[item.image_id]
        url = im.get("flickr_640_url") or im["flickr_url"]
        dest = img_dir / f"taco_{item.image_id:04d}.jpg"
        if not dest.exists():
            save_image(fetch(url), dest, args.max_side)
        (lbl_dir / dest.with_suffix(".txt").name).write_text("\n".join(item.lines) + ("\n" if item.lines else ""),
                                                             encoding="utf-8")
        return dest.name, im["file_name"], url

    rows, failed = [], 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [(item, pool.submit(get, item)) for item in items]
        for n, (item, fut) in enumerate(futures, 1):
            try:
                rows.append((item, *fut.result()))
            except Exception as e:
                failed += 1
                print(f"FAIL taco image {item.image_id}: {e}")
            if n % 100 == 0:
                print(f"  {n}/{len(futures)}")

    with (args.root / "yolo" / "sources.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "dataset", "original_file", "url", "license", "license_url"])
        for _, name, original, url in sorted(rows, key=lambda r: r[1]):
            w.writerow([name, "TACO", original, url, mapping.meta["license"], mapping.meta["license_url"]])

    boxes = Counter(CLASSES[int(line.split()[0])] for item, *_ in rows for line in item.lines)
    print(f"\nDone: {len(rows)} images -> {img_dir}   failed: {failed}")
    print("  " + "   ".join(f"{k}: {v}" for k, v in stats.items()))
    print(f"  background-only images kept: {sum(1 for item, *_ in rows if not item.lines)}")
    for c in CLASSES:
        print(f"  {c:<16} {boxes.get(c, 0):>5} boxes")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
