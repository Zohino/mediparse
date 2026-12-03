# /// script
# requires-python = ">=3.13"
#
# [tool.ty.environment]
# extra-paths = ["."]
# ///
"""Zapíše přeložené zprávy do korpusu a ohlásí, co chybí nebo nesedí s originálem.

Části rozdělené zprávy se skládají podle ``note_id`` v pořadí požadavků. Hlásí
se chybějící, přebývající a zdvojená čísla značek [[n]] a počet značek ___ se
porovná po obnově v každé části. Vady značek a poměr obsahu části mimo rozmezí
se pouze hlásí. Fakta o částech čte z parts.json. Výstup se k požadavku páruje
klíčem a požadavek s originálem hashem, takže do korpusu se nedostane překlad
jiné verze zprávy. Zpráva s uříznutou, prázdnou nebo anglickou částí jde bez
opakování do workdir/quarantine/ s textem a seznamem vad v defects.json. Text se
normalizuje stejně jako hooky repa, aby hash korpusu po commitu seděl s tím,
co prošlo auditem.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from lingua import IsoCode639_1, Language, LanguageDetectorBuilder
from markers import (
    MARKER,
    PLACEHOLDER,
    PlaceholderProblems,
    placeholder_problems,
    restore,
    restored_blanks,
)
from note_parts import content_chars, join
from records import (
    DEFECTS,
    LOG_FORMAT,
    OUTPUTS,
    PARTS,
    QUARANTINE,
    REQUESTS,
    SOURCE_LANG,
    TARGET_LANG,
    Record,
    read_records,
    record_files,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

logger = logging.getLogger(__name__)

# Krátké nejednoznačné hlavičky a laboratorní hodnoty zůstanou nerozhodnuté.
MIN_DISTANCE: Final = 0.5
# Dolní mez pokrývá konec D47 ≈ 0,90, horní zacyklení; pilot MIMIC (S58a)
# je potvrdil (min 0,914, p99 1,45).
CONTENT_RATIO: Final = (0.9, 1.6)
# Krátká hlavička vybočuje i při správném překladu kvůli jedinému slovu.
MIN_CONTENT_CHARS: Final = 100
_SOURCE = Language.from_iso_code_639_1(IsoCode639_1.from_str(SOURCE_LANG))
_DETECTOR = (
    LanguageDetectorBuilder
    .from_languages(
        _SOURCE, Language.from_iso_code_639_1(IsoCode639_1.from_str(TARGET_LANG))
    )
    .with_minimum_relative_distance(MIN_DISTANCE)
    .build()
)


def truncated(output: Record) -> bool:
    """Zda generování části skončilo předčasně.

    Returns:
        Zda důvod ukončení není stop.
    """
    return output["finish_reason"] != "stop"


def empty(output: Record) -> bool:
    """Zda část neobsahuje nic než bílé znaky.

    Returns:
        Zda chybí neprázdný text.
    """
    return not output["text"].strip()


def untranslated(output: Record) -> bool:
    """Zda část zůstala jistě ve zdrojovém jazyce.

    Returns:
        Zda detektor určil zdrojový jazyk.
    """
    # Hodnoty z rozšíření PyO3 nejsou singletony, porovnáváme rovnost.
    return _DETECTOR.detect_language_of(output["text"]) == _SOURCE


PART_DEFECTS: Final[Mapping[str, Callable[[Record], bool]]] = {
    "Uříznutý překlad": truncated,
    "Prázdný překlad": empty,
    "Anglický překlad": untranslated,
}


@dataclass(frozen=True)
class AssembledNote:
    """Složený překlad, vady značek, poměry obsahu a indexy vybočujících částí."""

    text: str
    source_chars: int
    truncated_parts: int
    empty_parts: int
    untranslated_parts: int
    defects: Mapping[str, tuple[int, ...]]
    placeholders: PlaceholderProblems
    mismatched_marker_parts: tuple[int, ...]
    content_ratios: tuple[float, ...]
    content_outlier_indices: tuple[int, ...]


def assemble(
    outputs: Sequence[Record],
    source: str,
    *,
    parts: Sequence[Record],
) -> AssembledNote:
    """Složí zprávu, normalizuje obě strany a změří vady překladu.

    Returns:
        Překlad s vrácenými značkami a počty vad.
    """
    joined = join([output["text"] for output in outputs])
    defects = {defect: tuple(map(defect, outputs)) for defect in PART_DEFECTS.values()}
    ratios = {
        index: content_chars(output["text"]) / part["content_chars"]
        for index, (output, part) in enumerate(zip(outputs, parts, strict=True))
        if part["content_chars"] >= MIN_CONTENT_CHARS
        and not any(defect[index] for defect in defects.values())
    }
    return AssembledNote(
        text=_normalized(restore(joined)),
        source_chars=len(_normalized(source)),
        truncated_parts=sum(defects[truncated]),
        empty_parts=sum(defects[empty]),
        untranslated_parts=sum(defects[untranslated]),
        defects={
            label: indices
            for label, defect in PART_DEFECTS.items()
            if (
                indices := tuple(
                    index for index, found in enumerate(defects[defect]) if found
                )
            )
        },
        placeholders=placeholder_problems(joined, _markers(source)),
        mismatched_marker_parts=tuple(
            index
            for index, (output, part) in enumerate(zip(outputs, parts, strict=True))
            if restored_blanks(output["text"]) != part["markers"]
        ),
        content_ratios=tuple(ratios.values()),
        content_outlier_indices=tuple(
            index
            for index, ratio in ratios.items()
            if not CONTENT_RATIO[0] <= ratio <= CONTENT_RATIO[1]
        ),
    )


def main() -> int:
    """Zapíše úplné překlady aktuálních originálů a ohlásí problémy.

    Returns:
        0 při úplném sběru včetně karantény, 1 při chybějícím překladu,
        změněném originálu, neplatném plánu nebo zprávě z karantény v korpusu.
        Vady značek ani poměr obsahu zápisu nebrání.
    """
    logging.basicConfig(format=LOG_FORMAT)
    logger.setLevel(logging.INFO)
    args = _parser().parse_args()
    plan = json.loads((args.workdir / REQUESTS).read_text(encoding="utf-8"))
    masking = plan.get("masking")
    if masking != PLACEHOLDER:
        logger.error("Neznámé maskování v %s: %r", REQUESTS, masking)
        return 1
    facts = _part_facts(args.workdir, plan)
    if facts is None:
        logger.error(
            "Fakta o částech (parts.json) chybí nebo nepatří k plánu, připravte plán znovu prepare.py."
        )
        return 1
    notes = _notes(plan["requests"])
    outputs = _outputs(args.workdir)
    incomplete = {
        "Originál se od přípravy změnil": [
            note_id
            for note_id, requests in notes.items()
            if any(_changed(request, args.source) for request in requests)
        ],
        "Chybí překlad": [
            note_id
            for note_id, requests in notes.items()
            if any(request["key"] not in outputs for request in requests)
        ],
    }
    flagged = set(itertools.chain.from_iterable(incomplete.values()))
    sources = {
        note_id: (args.source / f"{note_id}.txt").read_text(encoding="utf-8")
        for note_id in notes
        if note_id not in flagged
    }
    assembled = {
        note_id: assemble(
            [outputs[request["key"]] for request in notes[note_id]],
            source,
            parts=[facts[request["id"]] for request in notes[note_id]],
        )
        for note_id, source in sources.items()
    }
    quarantined = {note_id: note for note_id, note in assembled.items() if note.defects}
    conflicts = [
        note_id for note_id in quarantined if (args.target / f"{note_id}.txt").exists()
    ]
    if conflicts:
        logger.error(
            "Zpráva v karanténě už je v korpusu, odstraňte ji: %s", ", ".join(conflicts)
        )
        return 1
    complete = {
        note_id: note for note_id, note in assembled.items() if not note.defects
    }
    defects = {
        note_id: {
            label: [notes[note_id][index]["id"] for index in indices]
            for label, indices in note.defects.items()
        }
        for note_id, note in quarantined.items()
    }
    warnings = _warnings(complete, notes, defects)
    _write_quarantine(
        args.workdir / QUARANTINE,
        {note_id: note.text for note_id, note in quarantined.items()},
        defects,
    )
    args.target.mkdir(parents=True, exist_ok=True)
    for note_id, note in complete.items():
        (args.target / f"{note_id}.txt").write_text(note.text, encoding="utf-8")
    logger.info(
        "Zapsáno %d z %d překladů do %s.", len(complete), len(notes), args.target
    )
    for label, note_ids in incomplete.items():
        if note_ids:
            logger.error("%s: %s", label, ", ".join(note_ids))
    for label, request_ids in warnings.items():
        if request_ids:
            logger.warning("%s: %s", label, ", ".join(request_ids))
    return 1 if any(incomplete.values()) else 0


def _part_facts(workdir: Path, plan: Record) -> dict[str, Record] | None:
    try:
        part_facts = json.loads((workdir / PARTS).read_text(encoding="utf-8"))
        facts = part_facts["parts"]
        requests_sha256 = hashlib.sha256((workdir / REQUESTS).read_bytes()).hexdigest()
        request_ids = {request["id"] for request in plan["requests"]}
        if (
            part_facts["requests_sha256"] == requests_sha256
            and set(facts) == request_ids
            and all(
                type(fact[name]) is int
                for fact in facts.values()
                for name in ("markers", "content_chars")
            )
        ):
            return facts
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def _notes(requests: Sequence[Record]) -> dict[str, list[Record]]:
    notes: dict[str, list[Record]] = {}
    for request in requests:
        notes.setdefault(request["note_id"], []).append(request)
    return notes


def _write_quarantine(
    directory: Path,
    texts: Mapping[str, str],
    defects: Mapping[str, Mapping[str, Sequence[str]]],
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for path in directory.glob("*.txt"):
        path.unlink()
    for note_id, text in texts.items():
        (directory / f"{note_id}.txt").write_text(text, encoding="utf-8")
    (directory / DEFECTS).write_text(
        json.dumps(defects, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    logger.info("V karanténě %d zpráv v %s.", len(texts), directory)


def _outputs(workdir: Path) -> dict[str, Record]:
    return {
        record["key"]: record
        for path in record_files(workdir, OUTPUTS)
        for record in read_records(path)
    }


def _changed(request: Record, source: Path) -> bool:
    path = source / f"{request['note_id']}.txt"
    return (
        not path.exists()
        or hashlib.sha256(path.read_bytes()).hexdigest() != request["source_sha256"]
    )


def _normalized(text: str) -> str:
    return "".join(f"{line.rstrip()}\n" for line in text.strip().splitlines())


def _warnings(
    complete: Mapping[str, AssembledNote],
    notes: Mapping[str, Sequence[Record]],
    defects: Mapping[str, Mapping[str, Sequence[str]]],
) -> dict[str, list[str]]:
    warnings = _placeholder_problems(complete)
    for label, field in (
        ("Jiný počet značek ___ v části než ve vstupu", "mismatched_marker_parts"),
        ("Poměr obsahu části mimo rozmezí", "content_outlier_indices"),
    ):
        warnings[label] = [
            notes[note_id][index]["id"]
            for note_id, note in complete.items()
            for index in getattr(note, field)
        ]
    warnings.update({
        label: list(
            itertools.chain.from_iterable(
                note.get(label, ()) for note in defects.values()
            )
        )
        for label in PART_DEFECTS
    })
    return warnings


def _placeholder_problems(
    assembled: Mapping[str, AssembledNote],
) -> dict[str, list[str]]:
    labels = {
        "missing": "Chybí značky [[n]]",
        "extra": "Značky [[n]] navíc",
        "duplicated": "Zdvojené značky [[n]]",
    }
    found: dict[str, list[str]] = {label: [] for label in labels.values()}
    for note_id, note in assembled.items():
        problems = note.placeholders
        for field, label in labels.items():
            numbers = getattr(problems, field)
            if numbers:
                found[label].append(f"{note_id} ({', '.join(map(str, numbers))})")
    return found


def _markers(text: str) -> int:
    return len(MARKER.findall(text))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("build/translation"),
        help=f"adresář s {REQUESTS} a {OUTPUTS}",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("resources/synthetic/en"),
        help="adresář anglických originálů",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=Path("resources/synthetic/cs"),
        help="adresář, kam se zapíšou české zprávy",
    )
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
