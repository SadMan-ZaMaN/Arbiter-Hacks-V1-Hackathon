"""Tests for the city rules engine (app/rules.py)."""

from pathlib import Path

import pytest
import yaml

from app.classes import BIN_TYPES, CLASSES
from app.rules import CityRules, judge, load_all_rules, load_rules

RULES_DIR = Path(__file__).resolve().parent.parent / "rules"
EXAMPLE = RULES_DIR / "_example.yaml"


# Every city file in rules/ is checked automatically, including the ones you add later.
@pytest.mark.parametrize("path", sorted(RULES_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_every_city_file_is_valid(path):
    rules = load_rules(path)
    assert set(rules.items) == set(CLASSES)
    assert set(rules.bins) == set(BIN_TYPES)


def test_city_ids_are_unique():
    load_all_rules(RULES_DIR)  # raises if two files share an id


def test_item_in_right_bin_is_ok():
    rules = load_rules(EXAMPLE)
    v = judge(rules, "food_waste", "organics")
    assert v.ok
    assert v.message is None


def test_item_in_wrong_bin_gets_fix_message():
    rules = load_rules(EXAMPLE)
    v = judge(rules, "plastic_film", "recycling")
    assert not v.ok
    assert "trash" in v.message.lower()


def test_hazard_is_never_ok_in_any_bin():
    rules = load_rules(EXAMPLE)
    for bin_type in BIN_TYPES:
        v = judge(rules, "hazardous", bin_type)
        assert not v.ok
        assert v.hazard


def test_spanish_text():
    rules = load_rules(EXAMPLE)
    v = judge(rules, "glass", "trash", lang="es")
    assert v.item_name == "Botellas y frascos de vidrio"
    assert "reciclaje" in v.message


def test_unknown_language_falls_back_to_first():
    rules = load_rules(EXAMPLE)
    v = judge(rules, "glass", "trash", lang="fr")
    assert v.item_name == "Glass bottles & jars"


def _example_dict() -> dict:
    return yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))


def test_same_photo_different_city_different_verdict():
    """The whole point of config-driven rules: only the data changes, not the code."""
    city_a = CityRules.model_validate(_example_dict())
    raw_b = _example_dict()
    raw_b["jurisdiction"]["id"] = "no_glass_city"
    raw_b["items"]["glass"]["belongs_in"] = ["trash"]  # this city doesn't take glass
    city_b = CityRules.model_validate(raw_b)

    assert judge(city_a, "glass", "recycling").ok
    assert not judge(city_b, "glass", "recycling").ok


def test_missing_class_is_rejected():
    raw = _example_dict()
    del raw["items"]["foam"]
    with pytest.raises(ValueError, match="foam"):
        CityRules.model_validate(raw)


def test_typo_in_key_is_rejected():
    raw = _example_dict()
    raw["items"]["glass"]["belong_in"] = raw["items"]["glass"].pop("belongs_in")
    with pytest.raises(ValueError):
        CityRules.model_validate(raw)


def test_missing_translation_is_rejected():
    raw = _example_dict()
    del raw["items"]["textile"]["fix"]["es"]
    with pytest.raises(ValueError, match="textile.fix.*'es'"):
        CityRules.model_validate(raw)


def test_unknown_bin_is_rejected():
    raw = _example_dict()
    raw["items"]["glass"]["belongs_in"] = ["blue_bin"]
    with pytest.raises(ValueError):
        CityRules.model_validate(raw)


def test_real_cities_disagree_where_their_guides_do():
    """Same detection, two real cities: San Francisco recycles glass at the curb, Boise doesn't."""
    sf = load_rules(RULES_DIR / "san_francisco.yaml")
    boise = load_rules(RULES_DIR / "boise.yaml")
    assert judge(sf, "glass", "recycling").ok
    assert not judge(boise, "glass", "recycling").ok
    # SF: clothing belongs in no cart (donate). Boise: worn-out textiles may go in the trash.
    assert not judge(sf, "textile", "trash").ok
    assert judge(boise, "textile", "trash").ok
    # Both: batteries are a hazard in every cart.
    for city in (sf, boise):
        assert all(judge(city, "hazardous", b).hazard and not judge(city, "hazardous", b).ok for b in BIN_TYPES)


def test_city_with_a_third_language():
    sf = load_rules(RULES_DIR / "san_francisco.yaml")
    v = judge(sf, "food_waste", "recycling", lang="zh")
    assert v.item_name == "廚餘"
    assert "綠色堆肥桶" in v.message
