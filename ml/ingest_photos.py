"""Prepare raw phone photos for labeling.

For every photo this script:
  1. opens it (JPEG, PNG, WebP, or iPhone HEIC),
  2. reads when it was taken (used later to keep near-identical shots in the same split),
  3. turns the pixels the way the phone intended (EXIF orientation),
  4. shrinks it so the longest side is at most --max-side pixels,
  5. saves a clean JPEG with NO metadata (no GPS location, no phone model),
  6. names it <bin type>_<fingerprint>.jpg, so running the script twice never makes duplicates.
It also writes manifest.csv: one row per image with its bin type, capture time, the phone
model that took it and any sub-folder it came from. ml/split.py uses these to group photos
into scenes. The manifest stays on this computer (ml/data/ is gitignored); the images
themselves carry no metadata at all.

Put raw photos in one sub-folder per bin type (deeper sub-folders are allowed, e.g. one per
person or one per scene: a folder named like s07 is used as that scene's id):
    ml/data/raw/recycling/    ml/data/raw/organics/    ml/data/raw/trash/

Run from the repo root:
    python -m ml.ingest_photos
    python -m ml.ingest_photos --src ml/data/raw --dst ml/data/images --max-side 1600 --prune
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

from app.classes import BIN_TYPES

try:  # optional: lets Pillow open iPhone .HEIC files
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIC_SUPPORTED = True
except ImportError:
    HEIC_SUPPORTED = False

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}

# EXIF tag numbers (from the EXIF standard)
EXIF_SUB_IFD = 0x8769      # sub-section holding camera details
DATETIME_ORIGINAL = 36867  # when the shutter was pressed
DATETIME = 306             # when the file was last changed (fallback)
MAKE, MODEL = 271, 272     # phone maker and model, e.g. "samsung" "SM-A546E"


@dataclass
class Row:
    image: str        # output file name
    bin_type: str     # recycling / organics / trash (from the folder name)
    taken_at: str     # ISO time the photo was taken, or "" if unknown
    width: int
    height: int
    source_sha1: str  # fingerprint of the original file
    camera: str = ""     # phone maker + model, to tell different people's photos apart
    subfolder: str = ""  # folder path below the bin-type folder, e.g. "teammate1/s07" ("" if none)


def file_sha1(path: Path) -> str:
    """Fingerprint of the file's bytes: identical files always give the same value."""
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_taken_at(img: Image.Image) -> str:
    """Capture time from EXIF as an ISO string, or "" if the photo has none."""
    exif = img.getexif()
    raw = exif.get_ifd(EXIF_SUB_IFD).get(DATETIME_ORIGINAL) or exif.get(DATETIME)
    if not raw:
        return ""
    try:
        return datetime.strptime(str(raw).strip("\x00 "), "%Y:%m:%d %H:%M:%S").isoformat()
    except ValueError:
        return ""


def read_camera(img: Image.Image) -> str:
    """Phone maker and model from EXIF, e.g. "samsung SM-A546E", or "" if unknown."""
    exif = img.getexif()
    parts = [str(exif.get(tag, "")).strip("\x00 ") for tag in (MAKE, MODEL)]
    return " ".join(p for p in parts if p)


def clean_image(img: Image.Image, max_side: int) -> Image.Image:
    """Apply the stored rotation to the pixels, drop transparency, shrink. Returns a new image."""
    img = ImageOps.exif_transpose(img)  # phones save pixels sideways + a "rotate me" tag
    img = img.convert("RGB")            # JPEG can't store transparency (PNG alpha)
    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)  # only ever shrinks
    return img


def process_one(src: Path, sha1: str, bin_type: str, dst_dir: Path, max_side: int, subfolder: str = "") -> Row:
    name = f"{bin_type}_{sha1[:10]}.jpg"
    with Image.open(src) as img:
        taken_at = read_taken_at(img)  # read BEFORE cleaning: cleaning drops the metadata
        camera = read_camera(img)
        clean = clean_image(img, max_side)
    # No `exif=` argument, so Pillow writes no metadata at all.
    clean.save(dst_dir / name, "JPEG", quality=90)
    return Row(name, bin_type, taken_at, clean.width, clean.height, sha1, camera, subfolder)


def find_photos(src: Path) -> tuple[list[tuple[Path, str]], list[Path]]:
    """Photos inside the bin-type folders, plus image files found anywhere else (ignored)."""
    photos = []
    for bin_type in BIN_TYPES:
        folder = src / bin_type
        if folder.is_dir():
            photos += [(p, bin_type) for p in sorted(folder.rglob("*")) if p.suffix.lower() in IMAGE_EXTS]
    known = {p for p, _ in photos}
    strays = [p for p in sorted(src.rglob("*")) if p.suffix.lower() in IMAGE_EXTS and p not in known]
    return photos, strays


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=Path("ml/data/raw"))
    parser.add_argument("--dst", type=Path, default=Path("ml/data/images"))
    parser.add_argument("--max-side", type=int, default=1600)
    parser.add_argument("--prune", action="store_true", help="delete outputs whose source photo is gone")
    args = parser.parse_args(argv)

    if not args.src.is_dir():
        for bin_type in BIN_TYPES:
            (args.src / bin_type).mkdir(parents=True, exist_ok=True)
        folders = ", ".join(str(args.src / b) for b in BIN_TYPES)
        print(f"Created {folders}. Put your photos there and run again.")
        return 1
    args.dst.mkdir(parents=True, exist_ok=True)

    photos, strays = find_photos(args.src)
    for p in strays:
        print(f"SKIP (not inside a bin-type folder): {p}")

    rows: list[Row] = []
    seen: dict[str, Path] = {}
    failed = 0
    for path, bin_type in photos:
        if path.suffix.lower() in {".heic", ".heif"} and not HEIC_SUPPORTED:
            print(f"FAIL {path}: HEIC needs `pip install pillow-heif`")
            failed += 1
            continue
        sha1 = file_sha1(path)
        if sha1 in seen:
            print(f"SKIP duplicate: {path} is the same file as {seen[sha1]}")
            continue
        seen[sha1] = path
        try:
            sub = path.parent.relative_to(args.src / bin_type).as_posix()
            rows.append(process_one(path, sha1, bin_type, args.dst, args.max_side, "" if sub == "." else sub))
        except Exception as e:  # one broken file shouldn't stop the whole batch
            print(f"FAIL {path}: {e}")
            failed += 1

    rows.sort(key=lambda r: (r.taken_at, r.image))
    with (args.dst / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(Row.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)

    produced = {r.image for r in rows}
    stale = [p for p in args.dst.glob("*.jpg") if p.name not in produced]
    if stale and args.prune:
        for p in stale:
            p.unlink()
        print(f"Pruned {len(stale)} outputs whose source photo is gone.")
    elif stale:
        print(f"NOTE: {len(stale)} images in {args.dst} have no source photo any more (use --prune to delete).")

    counts = Counter(r.bin_type for r in rows)
    no_time = sum(1 for r in rows if not r.taken_at)
    print(f"\nDone: {len(rows)} images -> {args.dst}   failed: {failed}")
    for bin_type in BIN_TYPES:
        print(f"  {bin_type:<10} {counts.get(bin_type, 0)}")
    if no_time:
        print(f"WARNING: {no_time} photos have no capture time (sent through a chat app or screenshot?). "
              "Copy originals straight from the phone so near-identical shots can be grouped.")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
