"""Postupná redukce zápisu předpisu na název účinné látky."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from mediparse.domain.extraction_entity import normalized_name

if TYPE_CHECKING:
    from collections.abc import Iterator

_UNIT = r"(?:mg|mcg|g|kg|ml|l|units?|meq|mmol|hr|hour|day|actuation|puff|dose)"
_FORM = re.compile(
    r"(?<![\w-])(?:po|pr|im|sc|subcut|dr|oral|iv|intravenous|sl|sublingual|buccal|topical|"
    r"transdermal|nasal|rectal|vaginal|vag|otic|ophth|ophthalmic|neb|"
    r"nebulizer|soln?|solution|susp|suspension|inhaler|inhalation|aerosol|"
    r"mdi|hfa|diskus|spray|drops?|patch|cream|ointment|oint|lotion|gel|jelly|"
    r"foam|paste|powder|granules|packet|enema|supp|supps|suppository|"
    r"suppositories|liquid|elixir|syrup|viscous|injection|inj|infusion|"
    r"tablets?|tabs?|capsules?|caps?|chewable|lozenges?|gum|wafer|odt|xl|xr|"
    r"sr|er|cr|la|ec|ir|ds|ss|(?:immediate|extended|sustained|delayed)[ -]release|"
    r"disintegrating|once daily)(?![\w-])\.?"
)
_SALT = re.compile(
    r" (?:sodium|potassium|calcium|hydrochloride|hcl|sulfate|acetate|citrate|"
    r"phosphate|tartrate|bitartrate|succinate|maleate|malate|mesylate|besylate|"
    r"tosylate|fumarate|furoate|bromide|hydrobromide|nitrate|lactate|hyclate|"
    r"gluconate|carbonate|oxalate|propionate|valerate|decanoate|pamoate|proxetil|"
    r"(?:sodium|sod|na) (?:succinate|succ|phosphate))(?=$|[-/])"
)


def _strength_pattern(unit: str) -> re.Pattern[str]:
    number = r"\d[\d.,]*"
    quantity = rf"{number}\s*{unit}"
    return re.compile(
        rf"(?<![\w.])(?:{number}\s*[/-]\s*)*{quantity}"
        rf"(?:\s*[/-]\s*(?:{quantity}|{_UNIT}))*(?!\w)|\({number}[/-]{number}\)"
    )


_AMOUNT = _strength_pattern(_UNIT)
_STRENGTH = _strength_pattern(rf"(?:{_UNIT}|%)")


def _tidy(name: str) -> str:
    name = re.sub(r"(?<=\()\s+|\s+(?=\))", "", name).replace("()", "")
    return normalized_name(name).strip(" ,-_")


def drug_name_forms(name: str) -> Iterator[str]:
    """Vrátí stále kratší názvy bez síly, formy a nakonec soli.

    Yields:
        Normalizovaný název a jeho postupně redukované tvary.
    """
    name = normalized_name(name)
    yield name
    name = _tidy(
        re.sub(
            r"\((?![^()]*\b(?:flush|dwell|priming|clearance)\b)[^()]*\bprotocol\)",
            "",
            name.removeprefix("*nf*"),
        )
    )
    yield name
    # Koncentrace rozlišuje látku: albumin 25 je lék, holé albumin laboratorní hodnota.
    yield _tidy(_AMOUNT.sub("", name).replace("%", ""))
    name = _tidy(_STRENGTH.sub("", name))
    yield name
    name = _tidy(_FORM.sub("", name))
    yield name
    # Minerální sůl může být samostatná entita, proto se odstraňuje poslední.
    yield _tidy(_SALT.sub("", name))
