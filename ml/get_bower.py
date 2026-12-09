"""Convert the Bower waste dataset (phone photos, MIT license) to YOLO labels for our classes.

Download the data file first (about 225 MB, no account needed):
    curl -L -o ml/data/public/bower/train.parquet https://huggingface.co/datasets/BowerApp/bower-waste-annotations/resolve/main/data/train-00000-of-00001.parquet
Then:
    python -m ml.get_bower

The file is a Parquet table with ONE ROW PER BOX: the image bytes, the image size, an
"object" label (Battery, Bottle...), a "material" label (Glass - Coloured...) and the box
corners x1 y1 x2 y2. We turn it into COCO's shape (images + annotations + categories) so the
same tested code as TACO (ml/coco2yolo.py) does the mapping. A category here is the pair
"object | material", e.g. "Battery | Hazardous Waste".

Output (gitignored): ml/data/public/bower/yolo/{images,labels}/bower_0001.*, sources.csv
"""

from __future__ import annotations

import argparse
import csv
import io
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from app.classes import CLASSES
from ml.coco2yolo import build_labels, cap_background, load_mapping

SOURCE_URL = "https://huggingface.co/datasets/BowerApp/bower-waste-annotations"


def pair(obj: str | None, material: str | None) -> str:
    return f"{obj or 'None'} | {material or 'None'}"


def rows_to_coco(rows: list[dict]) -> tuple[dict, dict[int, bytes]]:
    """Group per-box rows into COCO images/annotations/categories. Also returns image bytes by id."""
    ids: dict[str, int] = {}
    images, annotations, blobs = [], [], {}
    cats: dict[str, int] = {}
    for r in rows:
        if r["image_id"] not in ids:
            iid = len(ids) + 1
            ids[r["image_id"]] = iid
            images.append({"id": iid, "width": r["image_width"], "height": r["image_height"],
                           "file_name": r["image_id"]})
            blobs[iid] = r["image"]["bytes"]
        name = pair(r["object"], r["material"])
        cid = cats.setdefault(name, len(cats))
        annotations.append({"image_id": ids[r["image_id"]], "category_id": cid,
                            "bbox": [r["x1"], r["y1"], r["x2"] - r["x1"], r["y2"] - r["y1"]]})
    categories = [{"id": i, "name": n} for n, i in cats.items()]
    return {"images": images, "annotations": annotations, "categories": categories}, blobs


def upright_like_boxes(data: bytes, width: int, height: int) -> Image.Image | None:
    """Return the image in the same pixel layout the boxes were drawn on, or None if unsure.

    Phones store pixels sideways plus a "rotate me" tag. The boxes match either the raw
    pixels or the rotated ones; the recorded width/height tells us which.
    """
    img = Image.open(io.BytesIO(data))
    if img.size == (width, height):
        return img                                  # boxes are on the raw pixels
    turned = ImageOps.exif_transpose(img)
    if turned.size == (width, height):
        return turned
    return None


def main(argv: list[str] | None = None) -> int:
    import pyarrow.parquet as pq  # only this script needs it

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("ml/data/public/bower"))
    parser.add_argument("--max-background", type=float, default=0.10)
    parser.add_argument("--max-side", type=int, default=1600)
    args = parser.parse_args(argv)

    rows = pq.read_table(args.root / "train.parquet").to_pylist()
    coco, blobs = rows_to_coco(rows)
    mapping = load_mapping("bower", [c["name"] for c in coco["categories"]])
    items, stats = build_labels(coco, mapping)
    items = cap_background(items, args.max_background)

    img_dir, lbl_dir = args.root / "yolo" / "images", args.root / "yolo" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    by_id = {im["id"]: im for im in coco["images"]}
    written, mismatched, boxes = [], 0, Counter()
    for item in items:
        im = by_id[item.image_id]
        pic = upright_like_boxes(blobs[item.image_id], im["width"], im["height"])
        if pic is None:
            mismatched += 1
            continue
        name = f"bower_{item.image_id:04d}"
        pic = pic.convert("RGB")
        pic.thumbnail((args.max_side, args.max_side), Image.Resampling.LANCZOS)
        pic.save(img_dir / f"{name}.jpg", "JPEG", quality=90)   # no metadata, no rotate tag
        (lbl_dir / f"{name}.txt").write_text("\n".join(item.lines) + ("\n" if item.lines else ""), encoding="utf-8")
        written.append((name, im["file_name"]))
        boxes.update(CLASSES[int(line.split()[0])] for line in item.lines)

    with (args.root / "yolo" / "sources.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "dataset", "original_file", "url", "license", "license_url"])
        for name, original in written:
            w.writerow([f"{name}.jpg", "Bower", original, SOURCE_URL, mapping.meta["license"], mapping.meta["license_url"]])

    print(f"Done: {len(written)} images -> {img_dir}   size mismatch skipped: {mismatched}")
    print("  " + "   ".join(f"{k}: {v}" for k, v in stats.items()))
    for c in CLASSES:
        print(f"  {c:<16} {boxes.get(c, 0):>5} boxes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
