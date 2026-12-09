"""Tests for the photo-cleaning script (ml/ingest_photos.py)."""

import csv

from PIL import Image
from PIL.TiffImagePlugin import IFDRational

from ml.ingest_photos import main

ORIENTATION = 0x0112
EXIF_SUB_IFD = 0x8769
GPS_IFD = 0x8825


def make_phone_photo(path, color="red", model="SM-A546E"):
    """A 40x20 image tagged like a phone photo: 'rotate 90° to display', phone model, capture time, GPS."""
    img = Image.new("RGB", (40, 20), color)
    exif = Image.Exif()
    exif[ORIENTATION] = 6  # 6 = "rotate 90° clockwise to display"
    exif[271], exif[272] = "samsung", model
    exif.get_ifd(EXIF_SUB_IFD)[36867] = "2026:12:08 10:30:00"
    gps = exif.get_ifd(GPS_IFD)
    gps[1] = "N"
    gps[2] = (IFDRational(23), IFDRational(48), IFDRational(0))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, exif=exif)


def run(tmp_path, *extra):
    src, dst = tmp_path / "raw", tmp_path / "out"
    code = main(["--src", str(src), "--dst", str(dst), *extra])
    return code, dst


def read_manifest(dst):
    with (dst / "manifest.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_photo_is_rotated_and_stripped(tmp_path):
    make_phone_photo(tmp_path / "raw" / "recycling" / "IMG_0001.jpg")
    code, dst = run(tmp_path)
    assert code == 0

    [row] = read_manifest(dst)
    assert row["bin_type"] == "recycling"
    assert row["taken_at"] == "2026-12-08T10:30:00"
    assert row["camera"] == "samsung SM-A546E"   # kept in the local manifest only
    assert row["subfolder"] == ""

    out = Image.open(dst / row["image"])
    assert out.size == (20, 40)           # rotation was applied to the pixels
    exif = out.getexif()
    assert ORIENTATION not in exif        # no leftover "rotate me" tag
    assert not exif.get_ifd(GPS_IFD)      # location is gone
    assert len(exif) == 0                 # no metadata at all


def test_large_photo_is_shrunk(tmp_path):
    path = tmp_path / "raw" / "trash" / "big.png"
    path.parent.mkdir(parents=True)
    Image.new("RGB", (4000, 3000)).save(path)
    _, dst = run(tmp_path, "--max-side", "1600")
    [row] = read_manifest(dst)
    assert (int(row["width"]), int(row["height"])) == (1600, 1200)  # aspect ratio kept


def test_duplicates_are_skipped_and_rerun_is_stable(tmp_path):
    make_phone_photo(tmp_path / "raw" / "organics" / "a.jpg")
    (tmp_path / "raw" / "organics" / "copy_of_a.jpg").write_bytes(
        (tmp_path / "raw" / "organics" / "a.jpg").read_bytes()
    )
    _, dst = run(tmp_path)
    first = read_manifest(dst)
    assert len(first) == 1                # the identical copy was skipped

    _, dst = run(tmp_path)                # running again changes nothing
    assert read_manifest(dst) == first
    assert len(list(dst.glob("*.jpg"))) == 1


def test_photos_outside_bin_folders_are_ignored(tmp_path):
    make_phone_photo(tmp_path / "raw" / "stray.jpg")
    make_phone_photo(tmp_path / "raw" / "recycling" / "ok.jpg", color="blue")
    _, dst = run(tmp_path)
    assert [r["bin_type"] for r in read_manifest(dst)] == ["recycling"]


def test_prune_removes_outputs_of_deleted_photos(tmp_path):
    a = tmp_path / "raw" / "trash" / "a.jpg"
    make_phone_photo(a)
    make_phone_photo(tmp_path / "raw" / "trash" / "b.jpg", color="green")
    _, dst = run(tmp_path)
    assert len(list(dst.glob("*.jpg"))) == 2

    a.unlink()
    run(tmp_path, "--prune")
    assert len(list(dst.glob("*.jpg"))) == 1


def test_missing_source_folder_creates_bin_folders(tmp_path):
    code, _ = run(tmp_path)
    assert code == 1
    for bin_type in ("recycling", "organics", "trash"):
        assert (tmp_path / "raw" / bin_type).is_dir()


def test_subfolder_is_recorded(tmp_path):
    make_phone_photo(tmp_path / "raw" / "organics" / "teammate1" / "s07" / "a.jpg")
    _, dst = run(tmp_path)
    [row] = read_manifest(dst)
    assert (row["bin_type"], row["subfolder"]) == ("organics", "teammate1/s07")
