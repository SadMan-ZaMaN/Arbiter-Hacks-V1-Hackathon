"""City rules engine: load a city's YAML rules and judge whether an item is in the right bin.

Each city gets one file in `rules/`. The file says, for every detection class,
which bin(s) the item belongs in and what to tell the resident if it is in the
wrong one. Code never hard-codes a city's rules: supporting a new city means
adding a YAML file, not changing Python.

Typical use:
    rules = load_rules("rules/_example.yaml")
    v = judge(rules, item="glass", bin_type="recycling", lang="es")
    v.ok        -> True / False
    v.message   -> what to tell the resident (None when the item is fine)
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from app.classes import BIN_TYPES, CLASSES

BinType = Literal["recycling", "organics", "trash"]


class _Strict(BaseModel):
    # Reject keys we don't know about, so a typo like `belong_in:` fails loudly
    # instead of being silently ignored.
    model_config = ConfigDict(extra="forbid")


class Jurisdiction(_Strict):
    id: str
    name: str
    source_url: str   # official page the rules were copied from
    retrieved: date   # when you copied them (rules change; this dates them)


class ItemRule(_Strict):
    name: dict[str, str]        # display name per language, e.g. {"en": "Glass", "es": "Vidrio"}
    belongs_in: list[BinType]   # bins where this item is allowed; [] = no cart (special drop-off)
    fix: dict[str, str]         # what to tell the resident when it's in the wrong bin
    hazard: bool = False        # True for fire/safety risks (batteries, vapes)


class CityRules(_Strict):
    jurisdiction: Jurisdiction
    languages: list[str]
    bins: dict[BinType, dict[str, str]]   # display name of each bin, per language
    items: dict[str, ItemRule]

    @model_validator(mode="after")
    def _check_complete(self) -> CityRules:
        """Every class and bin must have a rule, and every text must exist in every language."""
        problems: list[str] = []

        missing = [c for c in CLASSES if c not in self.items]
        unknown = [c for c in self.items if c not in CLASSES]
        if missing:
            problems.append(f"no rule for classes: {missing}")
        if unknown:
            problems.append(f"rules for unknown classes (typo?): {unknown}")

        missing_bins = [b for b in BIN_TYPES if b not in self.bins]
        if missing_bins:
            problems.append(f"no display name for bins: {missing_bins}")

        texts = {f"bins.{b}": names for b, names in self.bins.items()}
        for item, rule in self.items.items():
            texts[f"items.{item}.name"] = rule.name
            texts[f"items.{item}.fix"] = rule.fix
        for where, by_lang in texts.items():
            for lang in self.languages:
                if not by_lang.get(lang, "").strip():
                    problems.append(f"{where} is missing language '{lang}'")

        if problems:
            raise ValueError("; ".join(problems))
        return self


class Verdict(BaseModel):
    item: str
    bin_type: BinType
    ok: bool                  # True = the item is allowed in this bin
    hazard: bool
    belongs_in: list[BinType]
    item_name: str            # in the requested language
    message: str | None       # resident-facing fix text; None when ok


def load_rules(path: str | Path) -> CityRules:
    """Read and validate one city's rules file. Raises a clear error if anything is wrong."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    try:
        return CityRules.model_validate(raw)
    except ValueError as e:
        raise ValueError(f"{path.name}: {e}") from e


def load_all_rules(folder: str | Path = "rules") -> dict[str, CityRules]:
    """Load every *.yaml file in `folder`, keyed by jurisdiction id."""
    cities: dict[str, CityRules] = {}
    for path in sorted(Path(folder).glob("*.yaml")):
        rules = load_rules(path)
        if rules.jurisdiction.id in cities:
            raise ValueError(f"{path.name}: duplicate jurisdiction id '{rules.jurisdiction.id}'")
        cities[rules.jurisdiction.id] = rules
    return cities


def judge(rules: CityRules, item: str, bin_type: BinType, lang: str = "en") -> Verdict:
    """Decide whether `item` is allowed in `bin_type` under this city's rules."""
    if item not in rules.items:
        raise KeyError(f"unknown item class '{item}'")
    if bin_type not in BIN_TYPES:
        raise KeyError(f"unknown bin type '{bin_type}'")
    if lang not in rules.languages:
        lang = rules.languages[0]  # fall back to the city's first language

    rule = rules.items[item]
    ok = bin_type in rule.belongs_in
    return Verdict(
        item=item,
        bin_type=bin_type,
        ok=ok,
        hazard=rule.hazard,
        belongs_in=rule.belongs_in,
        item_name=rule.name[lang],
        message=None if ok else rule.fix[lang],
    )
