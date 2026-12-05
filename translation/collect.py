"""Zapíše přeložené zprávy do korpusu a ohlásí, co chybí nebo nesedí s originálem.

Části rozdělené zprávy se skládají podle ``note_id`` v pořadí požadavků. Hlásí
se chybějící, přebývající a zdvojená čísla značek [[n]] a počet značek ___ se
porovná po obnově v každé části. Vady značek a poměr obsahu části mimo rozmezí
se pouze hlásí. Fakta o částech čte z řádků plánu. Výstup se k požadavku páruje
klíčem a požadavek s originálem hashem, takže do korpusu se nedostane překlad
jiné verze zprávy. Zpráva s uříznutou, prázdnou nebo anglickou částí jde bez
opakování do workdir/quarantine/ s textem a seznamem vad v defects.json. Text se
normalizuje stejně jako hooky repa, aby hash korpusu po commitu seděl s tím,
co prošlo auditem. Zdroj i český korpus jsou tabulky parquet.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from contextlib import ExitStack
from dataclasses import dataclass, field
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Final

from corpus import SourceNote, cohort_notes, cohort_writer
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

from mediparse.domain.inputs import InvalidInputError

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


_PLACEHOLDER_LABELS: Final = {
    "missing": "Chybí značky [[n]]",
    "extra": "Značky [[n]] navíc",
    "duplicated": "Zdvojené značky [[n]]",
}
_PART_WARNINGS: Final = {
    "Jiný počet značek ___ v části než ve vstupu": "mismatched_marker_parts",
    "Poměr obsahu části mimo rozmezí": "content_outlier_indices",
}
_WARNING_LABELS: Final = (*_PLACEHOLDER_LABELS.values(), *_PART_WARNINGS, *PART_DEFECTS)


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


def defective(output: Record) -> bool:
    """Určí, zda část splňuje některý důvod karantény.

    Returns:
        Zda je část uříznutá, prázdná nebo anglická.
    """
    return any(defect(output) for defect in PART_DEFECTS.values())


def content_ratio(output: Record, part: Record) -> float | None:
    """Změří poměr obsahu dostatečně dlouhé části bez vady.

    Returns:
        Poměr obsahu nebo None pro krátkou či vadnou část.
    """
    if part["content_chars"] < MIN_CONTENT_CHARS or defective(output):
        return None
    return content_chars(output["text"]) / part["content_chars"]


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
    ratios = {
        index: ratio
        for index, (output, part) in enumerate(zip(outputs, parts, strict=True))
        if (ratio := content_ratio(output, part)) is not None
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
        změněném originálu, neplatném plánu nebo zdroji.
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
    try:
        result = _collect_notes(args, index)
    except InvalidInputError as error:
        logger.error("%s", error)  # ruff: ignore[error-instead-of-exception]
        return 1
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
    return int(any(result.incomplete.values()))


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
        default_factory=lambda: {label: [] for label in _WARNING_LABELS}
    )
    written: int = 0
    total: int = 0


def _collect_notes(
    args: argparse.Namespace, index: Mapping[str, tuple[Path, int]]
) -> _Collection:
    result = _Collection()
    with ExitStack() as stack:
        streams = {
            path: stack.enter_context(path.open("rb"))
            for path in record_files(args.workdir, OUTPUTS)
        }
        write = stack.enter_context(cohort_writer(args.target))
        sources = cohort_notes(args.source)
        source = next(sources, None)
        for note_id, requests in _note_groups(args.workdir):
            result.total += 1
            while source is not None and source.note_id < note_id:
                source = next(sources, None)
            changed = (
                source is None
                or source.note_id != note_id
                or any(
                    request["source_sha256"] != source.sha256 for request in requests
                )
            )
            missing = any(request["key"] not in index for request in requests)
            if changed:
                result.incomplete["Originál se od přípravy změnil"].append(note_id)
            if missing:
                result.incomplete["Chybí překlad"].append(note_id)
            if changed or missing or source is None:
                continue
            note = _assemble_indexed(requests, index, streams, source.text)
            _store_note(args.workdir, result, source, requests, note, write)
        # I zbytek zdroje musí splnit pořadí a jazyk, než zveřejníme cíl.
        for _ in sources:
            pass
    return result


def _store_note(  # ruff: ignore[too-many-arguments, too-many-positional-arguments]
    workdir: Path,
    result: _Collection,
    source: SourceNote,
    requests: Sequence[Record],
    note: AssembledNote,
    write: Callable[[SourceNote, str], None],
) -> None:
    note_id = source.note_id
    if note.defects:
        (workdir / QUARANTINE / f"{note_id}.txt").write_text(
            note.text, encoding="utf-8"
        )
        defects: dict[str, list[str]] = {}
        for label, indices in note.defects.items():
            ids = [requests[index]["id"] for index in indices]
            defects[label] = ids
            result.warnings[label].extend(ids)
        result.defects[note_id] = defects
        return
    write(source, note.text)
    result.written += 1
    for label, ids in _warnings(note_id, note, requests).items():
        result.warnings[label].extend(ids)


def _assemble_indexed(
    requests: Sequence[Record],
    index: Mapping[str, tuple[Path, int]],
    streams: Mapping[Path, BinaryIO],
    source: str,
) -> AssembledNote:
    outputs = []
    for request in requests:
        path, offset = index[request["key"]]
        stream = streams[path]
        stream.seek(offset)
        outputs.append(json.loads(stream.readline()))
    return assemble(outputs, source, parts=requests)


def _valid_plan(workdir: Path) -> bool:
    previous: str | None = None
    for request in plan_requests(workdir):
        note_id = request["note_id"]
        if previous is not None and note_id < previous:
            logger.error(
                "Plán není seřazený podle note_id: zpráva %s následuje po %s.",
                note_id,
                previous,
            )
            return False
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


def _normalized(text: str) -> str:
    return "".join(f"{line.rstrip()}\n" for line in text.strip().splitlines())


def _warnings(
    note_id: str,
    note: AssembledNote,
    requests: Sequence[Record],
) -> dict[str, list[str]]:
    warnings: dict[str, list[str]] = {}
    for attribute, label in _PLACEHOLDER_LABELS.items():
        numbers = getattr(note.placeholders, attribute)
        warnings[label] = (
            [f"{note_id} ({', '.join(map(str, numbers))})"] if numbers else []
        )
    for label, attribute in _PART_WARNINGS.items():
        warnings[label] = [requests[index]["id"] for index in getattr(note, attribute)]
    return warnings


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
        required=True,
        help="kohorta parquet",
    )
    parser.add_argument(
        "--target",
        type=Path,
        required=True,
        help="CS korpus parquet",
    )
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
