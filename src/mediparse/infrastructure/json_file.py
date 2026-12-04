"""Sdílený formát JSON souborů: zápis modelu a čtení JSON Lines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import RootModel

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping
    from pathlib import Path

    from pydantic import BaseModel


StringMapping = RootModel[dict[str, str]]


def write_model(path: Path, model: BaseModel) -> None:
    """Zapíše model jako JSON s odsazením 2 a koncovým řádkem v UTF-8 s LF.

    Chybějící nadřazený adresář založí a existující soubor přepíše.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"{model.model_dump_json(indent=2)}\n".encode())


def parse_lines[T: BaseModel](model: type[T]) -> Callable[[str], tuple[T, ...]]:
    """Vytvoří parser JSON Lines pro ``parse_file``.

    Prázdné řádky a řádky ze samých mezer nenesou záznam, proto se přeskočí.

    Returns:
        Funkce, která převede text na modely v pořadí řádků.
    """

    def parse(content: str) -> tuple[T, ...]:
        # splitlines() láme i na U+0085 a U+2028, které JSON v řetězci připouští.
        return tuple(json_lines(content.split("\n"), model))

    return parse


def json_lines[T: BaseModel](lines: Iterable[str], model: type[T]) -> Iterator[T]:
    """Čte modely JSON Lines a přeskakuje prázdné řádky i řádky ze samých mezer.

    Yields:
        Modely v pořadí neprázdných řádků.

    Raises:
        ValidationError: Neprázdný řádek neodpovídá schématu modelu.
    """
    for line in lines:
        if line.strip():
            yield model.model_validate_json(line)


@dataclass(frozen=True)
class JsonModelFile:
    """Souborový výstup manifestu ve formátu JSON."""

    path: Path

    def write(self, manifest: BaseModel) -> None:
        """Zapíše manifest jednotným formátem."""
        write_model(self.path, manifest)


@dataclass(frozen=True)
class StringMappingFile:
    """JSON soubor uspořádaného mapování řetězců."""

    path: Path

    def write(self, manifest: Mapping[str, str]) -> None:
        """Zapíše mapování ve vstupním pořadí."""
        write_model(self.path, StringMapping(dict(manifest)))
