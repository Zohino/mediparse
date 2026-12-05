"""Diagnostika pilotu podle kontextu a výsledku tokenů, nikoli pravidla sběru.

Zkomolení a přečíslování rozlišují možné opravy obnovy značek. Krátké části
ukazují na vynechaný obsah, laboratorní a sousední značky na slévání či přepis.
Převody jednotek oddělují lokalizaci od vypuštění; nepřesné převody mění údaj.
Přeformátování čísla ztrátou není. Další postup určí agregáty v S61f2.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from itertools import chain, repeat
from typing import TYPE_CHECKING, Final

from collect import CONTENT_RATIO, PART_DEFECTS, content_ratio
from markers import MARKER, NUMBERED, mask, restore, restored_blanks
from note_parts import join

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.translation_pilot import DefectContext, DefectKind, DefectOutcome

if TYPE_CHECKING:
    from collections.abc import Sequence

    from records import Record

# Čas s anglickou zkratkou a velkým názvem materiálu odlišuje laboratorní řádek.
LAB = re.compile(r"\d{1,2}:\d{2}\s*[AP]M\s+[A-Z]{3,}")
SOURCE_NUMBER = re.compile(r"\d+(?:\.\d+)?")
TARGET_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
# Rozsah 90 až 110 omezuje interpretaci teploty na hodnoty ve stupních Fahrenheita.
TEMPERATURE = re.compile(
    r"\b(?:VS|Vitals|T|Tmax|Tm|Tc|Temp|Temperature)\b\s*:?\s*(\d{2,3}(?:\.\d+)?)"
)
WEIGHT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:lb|lbs|pounds)\b", re.IGNORECASE)
SOURCE_TIME = re.compile(r"(\d{1,2}):(\d{2})(?:\s*([AP])M)?")
TARGET_TIME = re.compile(r"(?<![\d.,:])(\d{1,2})[:.](\d{2})(?!\d)")
LIST_INDEX = re.compile(r"^[ \t]*(\d+)[.)]\s", re.MULTILINE)
ADJACENT = re.compile(r"\]\][ \t,.;:/-]*\[\[")
FAHRENHEIT_RANGE: Final = (90, 110)
HALF_DAY: Final = 12
SMALL_INTEGER: Final = 10
LB_TO_KG = Decimal("0.45359237")
# Sonda ukázala i chybné převody modelu do 1 °C; nepřesnost vykazujeme zvlášť.
CONVERSION_TOLERANCE = Decimal(1)

Counts = Counter[tuple[DefectKind, DefectContext, DefectOutcome]]
Losses = Counter[tuple[str, DefectContext]]


def note_defects(
    outputs: Sequence[Record], source: str, parts: Sequence[Record]
) -> Counts:
    """Rozdělí všechny zdrojové značky a čísla do kategorií.

    Returns:
        Nenulové počty tokenů podle druhu, kontextu a výsledku.

    Raises:
        InvalidInputError: Počet značek nesouhlasí nebo zdroj obsahuje číslovanou značku.
    """
    if NUMBERED.search(source):
        msg = "Zdroj obsahuje číslovanou značku, kterou diagnostika neodliší."
        raise InvalidInputError(msg)
    if sum(part["markers"] for part in parts) != len(MARKER.findall(source)):
        msg = "Počet značek plánu neodpovídá zdroji."
        raise InvalidInputError(msg)
    joined = join([output["text"] for output in outputs])
    fallbacks = [
        _fallback(output, part) for output, part in zip(outputs, parts, strict=True)
    ]
    counts = _marker_counts(outputs, mask(source), parts, joined, fallbacks)
    fallback: DefectOutcome = "dropped"
    if "quarantined" in fallbacks:
        fallback = "quarantined"
    elif "short_part" in fallbacks:
        fallback = "short_part"
    counts.update(_number_counts(source, restore(joined), fallback))
    return +counts


def _fallback(output: Record, part: Record) -> DefectOutcome:
    if any(defect(output) for defect in PART_DEFECTS.values()):
        return "quarantined"
    ratio = content_ratio(output, part)
    return "short_part" if ratio is not None and ratio < CONTENT_RATIO[0] else "dropped"


def _lab_lines(text: str) -> list[re.Match[str]]:
    return [line for line in re.finditer(r"[^\n]+", text) if LAB.search(line[0])]


def _marker_counts(
    outputs: Sequence[Record],
    masked: str,
    parts: Sequence[Record],
    joined: str,
    fallbacks: Sequence[DefectOutcome],
) -> Counts:
    counts: Counts = Counter()
    kept = {int(number) for number in NUMBERED.findall(joined)}
    locations = chain.from_iterable(
        repeat(index, part["markers"]) for index, part in enumerate(parts)
    )
    labs = _lab_lines(masked)
    adjacent = list(ADJACENT.finditer(masked))
    for match, index in zip(NUMBERED.finditer(masked), locations, strict=True):
        number = int(match[1])
        context: DefectContext = "other"
        if any(_inside(match, line) for line in labs):
            context = "lab"
        elif any(
            match.start() < pair.end() and pair.start() < match.end()
            for pair in adjacent
        ):
            context = "adjacent"
        outcome = _marker_outcome(
            number,
            outputs[index]["text"],
            parts[index]["markers"],
            kept,
            fallbacks[index],
        )
        counts["marker", context, outcome] += 1
    return counts


def _marker_outcome(
    number: int,
    text: str,
    expected: int,
    kept: set[int],
    fallback: DefectOutcome,
) -> DefectOutcome:
    if number in kept:
        return "kept"
    if re.search(rf"\[\s*(?<!\d){number}(?!\d)\s*[\].]", text):
        return "malformed"
    if restored_blanks(text) == expected:
        return "renumbered"
    return fallback


def _number_contexts(
    source: str, tokens: Sequence[re.Match[str]], times: Sequence[re.Match[str]]
) -> dict[int, DefectContext]:
    temperatures = {
        m.span(1)
        for m in TEMPERATURE.finditer(source)
        if FAHRENHEIT_RANGE[0] <= Decimal(m[1]) <= FAHRENHEIT_RANGE[1]
    }
    weights = {m.span(1) for m in WEIGHT.finditer(source)}
    indices = {m.span(1) for m in LIST_INDEX.finditer(source)}
    labs = _lab_lines(source)
    contexts: dict[int, DefectContext] = {}
    for token in tokens:
        if token.span() in temperatures:
            context: DefectContext = "temperature"
        elif token.span() in weights:
            context = "weight"
        elif any(_inside(token, line) for line in labs):
            context = "lab"
        elif any(_inside(token, time) for time in times):
            context = "time"
        elif token.span() in indices:
            context = "list_index"
        elif "." not in token[0] and Decimal(token[0]) <= SMALL_INTEGER:
            context = "small_integer"
        else:
            context = "other"
        contexts[token.start()] = context
    return contexts


def _inside(token: re.Match[str], match: re.Match[str]) -> bool:
    return match.start() <= token.start() and token.end() <= match.end()


def _match_times(
    times: Sequence[re.Match[str]],
    target: str,
    tokens: Sequence[re.Match[str]],
    contexts: dict[int, DefectContext],
) -> tuple[Counts, set[int], list[re.Match[str]]]:
    counts: Counts = Counter()
    # Český 24h zápis mění hodinu, nikoli údaj; párujeme celý čas před hodnotami.
    # Tečka může patřit desetinnému údaji; dvojtečka má přednost před zálohou.
    targets = sorted(
        TARGET_TIME.finditer(target), key=lambda match: ":" not in match[0]
    )
    consumed: list[re.Match[str]] = []
    used_source: set[int] = set()
    for time in times:
        hour, minute = int(time[1]), int(time[2])
        if time[3] == "P" and hour < HALF_DAY:
            hour += HALF_DAY
        elif time[3] == "A" and hour == HALF_DAY:
            hour = 0
        match = next(
            (t for t in targets if (int(t[1]), int(t[2])) == (hour, minute)), None
        )
        if match is None:
            continue
        targets.remove(match)
        consumed.append(match)
        for token in (token for token in tokens if _inside(token, time)):
            group = 1 if token.start() == time.start(1) else 2
            outcome: DefectOutcome = (
                "kept" if token[0] == match[group] else "reformatted"
            )
            counts["number", contexts[token.start()], outcome] += 1
            used_source.add(token.start())
    return counts, used_source, consumed


def _norm(text: str) -> str:
    return format(Decimal(text.replace(",", ".")).normalize(), "f")


def _number_counts(source: str, target: str, fallback: DefectOutcome) -> Counts:
    tokens = list(SOURCE_NUMBER.finditer(source))
    times = list(SOURCE_TIME.finditer(source))
    contexts = _number_contexts(source, tokens, times)
    counts, used_source, used_target = _match_times(times, target, tokens, contexts)
    groups: dict[str, list[re.Match[str]]] = defaultdict(list)
    for token in tokens:
        if token.start() not in used_source:
            groups[_norm(token[0])].append(token)
    target_raw = Counter(
        token[0].replace(",", ".")
        for token in TARGET_NUMBER.finditer(target)
        if not any(_inside(token, match) for match in used_target)
    )
    target_norm: Counter[str] = Counter()
    for raw, count in target_raw.items():
        target_norm[_norm(raw)] += count
    # Jen přebytky mohou představovat převod: jinak by se spotřeboval např. tep.
    surplus = target_norm - Counter({
        value: len(group) for value, group in groups.items()
    })
    losses: Losses = Counter()
    for value, group in groups.items():
        variants = {contexts[token.start()] for token in group}
        context: DefectContext = variants.pop() if len(variants) == 1 else "mixed"
        lost = max(0, len(group) - target_norm[value])
        source_raw = Counter(token[0] for token in group)
        raw_lost = sum((source_raw - target_raw).values())
        counts["number", context, "kept"] += len(group) - raw_lost
        counts["number", context, "reformatted"] += raw_lost - lost
        losses[value, context] = lost
    conversions, losses, _ = _conversions(losses, surplus)
    counts.update(conversions)
    for (_, context), lost in losses.items():
        counts["number", context, fallback] += lost
    return counts


def _converted(value: str, context: DefectContext) -> Decimal:
    return (
        (Decimal(value) - 32) * 5 / 9
        if context == "temperature"
        else Decimal(value) * LB_TO_KG
    )


def _conversions(
    losses: Losses, surplus: Counter[str]
) -> tuple[Counts, Losses, Counter[str]]:
    remaining = losses.copy()
    available = surplus.copy()
    counts: Counts = Counter()
    for outcome, candidates_for in (
        ("converted", _exact_candidates),
        ("converted_inexact", _inexact_candidates),
    ):
        for (value, context), lost in remaining.items():
            if context not in {"temperature", "weight"} or not lost:
                continue
            for candidate in candidates_for(_converted(value, context), available):
                taken = min(remaining[value, context], available[candidate])
                counts["number", context, outcome] += taken
                remaining[value, context] -= taken
                available[candidate] -= taken
    return counts, remaining, available


def _exact_candidates(value: Decimal, surplus: Counter[str]) -> list[str]:
    rounded = {
        _norm(str(value.quantize(Decimal(step), ROUND_HALF_UP)))
        for step in ("0.1", "1")
    }
    return [
        candidate
        for candidate in surplus
        if candidate in rounded and surplus[candidate] > 0
    ]


def _inexact_candidates(value: Decimal, surplus: Counter[str]) -> list[str]:
    return sorted(
        (
            candidate
            for candidate in surplus
            if surplus[candidate] > 0
            and abs(Decimal(candidate) - value) <= CONVERSION_TOLERANCE
        ),
        key=lambda candidate: (abs(Decimal(candidate) - value), Decimal(candidate)),
    )
