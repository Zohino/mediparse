"""Zapíše přeložené zprávy do korpusu a ohlásí, co chybí nebo nesedí s originálem.

Části rozdělené zprávy se skládají podle ``note_id`` v pořadí požadavků. Hlásí
se chybějící, přebývající a zdvojená čísla značek [[n]] a počet značek ___ se
porovná po obnově v každé části. Vady značek a poměr obsahu části mimo rozmezí
se pouze hlásí. Fakta o částech čte z řádků plánu. Výstup se k požadavku páruje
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
from contextlib import ExitStack
from dataclasses import dataclass, field
from operator import itemgetter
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
    QUARANTINE,
    REQUESTS,
    SOURCE_LANG,
    TARGET_LANG,
    Record,
    plan_header,
    plan_requests,
    record_files,
    record_lines,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from typing import BinaryIO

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
    defects = {
        defect: tuple(index for index, output in enumerate(outputs) if defect(output))
        for defect in PART_DEFECTS.values()
    }
    defective_indices = set(itertools.chain.from_iterable(defects.values()))
    ratios = {
        index: content_chars(output["text"]) / part["content_chars"]
        for index, (output, part) in enumerate(zip(outputs, parts, strict=True))
        if part["content_chars"] >= MIN_CONTENT_CHARS and index not in defective_indices
    }
    return AssembledNote(
        text=_normalized(restore(joined)),
        source_chars=len(_normalized(source)),
        truncated_parts=len(defects[truncated]),
        empty_parts=len(defects[empty]),
        untranslated_parts=len(defects[untranslated]),
        defects={
            label: defects[defect]
            for label, defect in PART_DEFECTS.items()
            if defects[defect]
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
    header = plan_header(args.workdir)
    masking = header.get("masking")
    if masking != PLACEHOLDER:
        logger.error("Neznámé maskování v %s: %r", REQUESTS, masking)
        return 1
    # Druhý průchod stojí I/O, ale odmítne neplatný plán před prvním zápisem
    # bez držení všech tokenů a textů kohorty v paměti.
    if not _valid_plan(args.workdir):
        return 1
    index = _output_index(args.workdir)
    quarantine = args.workdir / QUARANTINE
    quarantine.mkdir(parents=True, exist_ok=True)
    for path in quarantine.glob("*.txt"):
        path.unlink()
    (quarantine / DEFECTS).unlink(missing_ok=True)
    args.target.mkdir(parents=True, exist_ok=True)
    result = _collect_notes(args, index)
    (quarantine / DEFECTS).write_text(
        json.dumps(result.defects, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    logger.info("V karanténě %d zpráv v %s.", len(result.defects), quarantine)
    logger.info(
        "Zapsáno %d z %d překladů do %s.", result.written, result.total, args.target
    )
    for label, note_ids in result.incomplete.items():
        if note_ids:
            logger.error("%s: %s", label, ", ".join(note_ids))
    for label, request_ids in result.warnings.items():
        if request_ids:
            logger.warning("%s: %s", label, ", ".join(request_ids))
    if result.conflicts:
        logger.error(
            "Zpráva v karanténě už je v korpusu, odstraňte ji: %s",
            ", ".join(result.conflicts),
        )
    return int(any(result.incomplete.values()) or bool(result.conflicts))


@dataclass
class _Collection:
    incomplete: dict[str, list[str]] = field(
        default_factory=lambda: {
            "Originál se od přípravy změnil": [],
            "Chybí překlad": [],
        }
    )
    defects: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    warnings: dict[str, list[str]] = field(
        default_factory=lambda: _warnings({}, {}, {})
    )
    conflicts: list[str] = field(default_factory=list)
    written: int = 0
    total: int = 0


def _collect_notes(
    args: argparse.Namespace, index: Mapping[str, tuple[Path, int]]
) -> _Collection:
    result = _Collection()
    quarantine = args.workdir / QUARANTINE
    with ExitStack() as stack:
        streams = {
            path: stack.enter_context(path.open("rb"))
            for path in record_files(args.workdir, OUTPUTS)
        }
        for note_id, requests in _note_groups(args.workdir):
            result.total += 1
            changed = any(_changed(request, args.source) for request in requests)
            missing = any(request["key"] not in index for request in requests)
            if changed:
                result.incomplete["Originál se od přípravy změnil"].append(note_id)
            if missing:
                result.incomplete["Chybí překlad"].append(note_id)
            if changed or missing:
                continue
            note = _assemble_indexed(requests, index, streams, args.source)
            if note.defects:
                (quarantine / f"{note_id}.txt").write_text(note.text, encoding="utf-8")
                result.defects[note_id] = {
                    label: [requests[i]["id"] for i in indices]
                    for label, indices in note.defects.items()
                }
            else:
                (args.target / f"{note_id}.txt").write_text(note.text, encoding="utf-8")
                result.written += 1
            if note.defects and (args.target / f"{note_id}.txt").exists():
                result.conflicts.append(note_id)
            current = _warnings(
                {} if note.defects else {note_id: note},
                {note_id: requests},
                {note_id: result.defects[note_id]} if note.defects else {},
            )
            for label, ids in current.items():
                result.warnings[label].extend(ids)
    return result


def _assemble_indexed(
    requests: Sequence[Record],
    index: Mapping[str, tuple[Path, int]],
    streams: Mapping[Path, BinaryIO],
    source: Path,
) -> AssembledNote:
    outputs = []
    for request in requests:
        path, offset = index[request["key"]]
        stream = streams[path]
        stream.seek(offset)
        outputs.append(json.loads(stream.readline()))
    text = (source / f"{requests[0]['note_id']}.txt").read_text(encoding="utf-8")
    return assemble(outputs, text, parts=requests)


def _valid_plan(workdir: Path) -> bool:
    seen: set[str] = set()
    previous: str | None = None
    for request in plan_requests(workdir):
        note_id = request["note_id"]
        if note_id != previous and note_id in seen:
            logger.error(
                "Plán není seřazený po zprávách: části zprávy %s nejsou za sebou.",
                note_id,
            )
            return False
        seen.add(note_id)
        previous = note_id
        if any(
            type(request.get(name)) is not int for name in ("markers", "content_chars")
        ):
            logger.error(
                "Plán neobsahuje fakta o částech, připravte ho znovu prepare.py."
            )
            return False
    return True


def _note_groups(workdir: Path) -> Iterator[tuple[str, list[Record]]]:
    for note_id, requests in itertools.groupby(
        plan_requests(workdir), key=itemgetter("note_id")
    ):
        yield note_id, list(requests)


def _output_index(workdir: Path) -> dict[str, tuple[Path, int]]:
    # Texty celé kohorty by zabraly GB; index ponechá jen cestu a posun.
    index: dict[str, tuple[Path, int]] = {}
    for path in record_files(workdir, OUTPUTS):
        for offset, line in record_lines(path):
            index[json.loads(line)["key"]] = (path, offset)
    return index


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
    for label, attribute in (
        ("Jiný počet značek ___ v části než ve vstupu", "mismatched_marker_parts"),
        ("Poměr obsahu části mimo rozmezí", "content_outlier_indices"),
    ):
        warnings[label] = [
            notes[note_id][index]["id"]
            for note_id, note in complete.items()
            for index in getattr(note, attribute)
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
        for attribute, label in labels.items():
            numbers = getattr(problems, attribute)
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
