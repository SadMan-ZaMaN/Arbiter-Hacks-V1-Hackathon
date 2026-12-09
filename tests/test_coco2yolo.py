"""Tests for converting public COCO datasets into YOLO labels for our classes."""

from pathlib import Path

import pytest
import yaml

from app.classes import CLASSES
from ml.coco2yolo import ImageLabels, build_labels, cap_background, coco_to_yolo_box, load_mapping


def write_map(tmp_path: Path, body: dict) -> Path:
    p = tmp_path / "map.yaml"
    p.write_text(yaml.safe_dump({"toy": body}), encoding="utf-8")
    return p


TOY_MAP = {
    "source": "x", "license": "CC BY 4.0", "license_url": "x", "citation": "x",
    "classes": {"plastic_film": ["Bag"], "glass": ["Jar"]},
    "background": ["Can"],
    "drop_image": ["Mystery"],
    "exclude_images": ["photo3.jpg"],
}
TOY_CATS = ["Bag", "Jar", "Can", "Mystery"]


def toy_coco() -> dict:
    return {
        "categories": [{"id": i, "name": n} for i, n in enumerate(TOY_CATS)],
        "images": [{"id": 1, "width": 200, "height": 100},
                   {"id": 2, "width": 200, "height": 100},
                   {"id": 3, "width": 200, "height": 100},
                   {"id": 4, "width": 200, "height": 100, "file_name": "photo3.jpg"}],
        "annotations": [
            {"image_id": 1, "category_id": 0, "bbox": [20, 10, 40, 20]},   # Bag -> plastic_film
            {"image_id": 1, "category_id": 2, "bbox": [0, 0, 10, 10]},     # Can -> background
            {"image_id": 2, "category_id": 3, "bbox": [0, 0, 10, 10]},     # Mystery -> drop image 2
            {"image_id": 3, "category_id": 2, "bbox": [0, 0, 10, 10]},     # only background
        ],
    }


def test_box_conversion_math():
    # 40x20 box whose top-left is (20, 10) in a 200x100 image: centre (40, 20)
    assert coco_to_yolo_box([20, 10, 40, 20], 200, 100) == pytest.approx((0.2, 0.2, 0.2, 0.2))


def test_box_clipped_to_image():
    # box spills 10 px past the right edge: only the visible part counts
    cx, cy, w, h = coco_to_yolo_box([180, 0, 30, 100], 200, 100)
    assert (cx, w) == pytest.approx((0.95, 0.1))
    assert (cy, h) == pytest.approx((0.5, 1.0))


def test_box_with_no_area_is_rejected():
    assert coco_to_yolo_box([10, 10, 0, 5], 200, 100) is None
    assert coco_to_yolo_box([250, 10, 20, 5], 200, 100) is None   # entirely outside


def test_build_labels_maps_drops_and_ignores(tmp_path):
    m = load_mapping("toy", TOY_CATS, write_map(tmp_path, TOY_MAP))
    items, stats = build_labels(toy_coco(), m)
    by_id = {i.image_id: i for i in items}
    assert 2 not in by_id                                  # "Mystery" dropped the whole image
    assert by_id[1].lines == [f"{CLASSES.index('plastic_film')} 0.200000 0.200000 0.200000 0.200000"]
    assert by_id[3].lines == []                            # kept as a background-only image
    assert stats["images_dropped"] == 1 and stats["boxes_background"] == 2
    assert 4 not in by_id and stats["images_excluded"] == 1   # listed in exclude_images


@pytest.mark.parametrize("change, message", [
    (lambda m: m["background"].remove("Can"), "not mapped anywhere"),
    (lambda m: m["background"].append("Bag"), "listed twice"),
    (lambda m: m["background"].append("Cann"), "typo"),
    (lambda m: m["classes"].update({"plastik": ["Can"]}), "not one of our classes"),
])
def test_mapping_mistakes_are_refused(tmp_path, change, message):
    body = yaml.safe_load(yaml.safe_dump(TOY_MAP))   # deep copy
    change(body)
    with pytest.raises(ValueError, match=message):
        load_mapping("toy", TOY_CATS, write_map(tmp_path, body))


def test_background_images_capped():
    items = [ImageLabels(i, ["0 0.5 0.5 0.1 0.1"]) for i in range(90)] + [ImageLabels(100 + i, []) for i in range(50)]
    kept = cap_background(items, max_frac=0.10)
    empty = sum(1 for i in kept if not i.lines)
    assert len(kept) - empty == 90          # every labeled image survives
    assert empty == 10                      # 10 of 100 = 10%


def test_real_class_map_is_consistent():
    """Every name in ml/class_map.yaml is placed once and every target is one of our classes."""
    cfg = yaml.safe_load(Path("ml/class_map.yaml").read_text(encoding="utf-8"))
    for dataset, body in cfg.items():
        names = [n for v in body["classes"].values() for n in (v or [])]
        names += (body.get("background") or []) + (body.get("drop_image") or [])
        load_mapping(dataset, list(dict.fromkeys(names)))   # raises on duplicates or unknown classes


def test_bower_rows_become_coco():
    from ml.get_bower import rows_to_coco
    rows = [
        {"image_id": "A", "image_width": 100, "image_height": 50, "image": {"bytes": b"a"},
         "object": "Battery", "material": "Hazardous Waste", "x1": 10, "y1": 5, "x2": 30, "y2": 25},
        {"image_id": "A", "image_width": 100, "image_height": 50, "image": {"bytes": b"a"},
         "object": None, "material": "Textiles", "x1": 0, "y1": 0, "x2": 10, "y2": 10},
        {"image_id": "B", "image_width": 80, "image_height": 80, "image": {"bytes": b"b"},
         "object": "Battery", "material": "Hazardous Waste", "x1": 0, "y1": 0, "x2": 8, "y2": 8},
    ]
    coco, blobs = rows_to_coco(rows)
    assert [im["id"] for im in coco["images"]] == [1, 2]                 # one image per image_id
    assert {c["name"] for c in coco["categories"]} == {"Battery | Hazardous Waste", "None | Textiles"}
    assert coco["annotations"][0]["bbox"] == [10, 5, 20, 20]             # corners -> x, y, w, h
    assert blobs == {1: b"a", 2: b"b"}
