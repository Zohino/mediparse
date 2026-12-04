"""Sdílí jazykový pár, formát pracovního adresáře, shard, log, validaci voleb a atomický zápis."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator
    from pathlib import Path

type Record = dict[str, Any]

LOG_FORMAT: Final = "%(asctime)s %(levelname)s %(message)s"

SOURCE_LANG: Final = "en"
TARGET_LANG: Final = "cs"

QUARANTINE: Final = "quarantine"
DEFECTS: Final = "defects.json"

REQUESTS: Final = "requests.jsonl"
OUTPUTS: Final = "outputs.jsonl"
RUNS: Final = "runs.jsonl"
BATCHES: Final = "batches.jsonl"


def record_lines(path: Path) -> Iterator[tuple[int, bytes]]:
    """Vrátí posuny a bajty neprázdných úplných řádků existujícího souboru.

    Yields:
        Posun začátku a řádek ukončený LF.
    """
    if not path.exists():
        return
    with path.open("rb") as stream:
        offset = 0
        for line in stream:
            # Cizí shard se může zapisovat i uprostřed vícebajtového znaku.
            if line.endswith(b"\n") and line.strip():
                yield offset, line
            offset += len(line)


def read_records(path: Path) -> Iterator[Record]:
    """Čte úplné záznamy JSON Lines, chybějící soubor přeskočí.

    Yields:
        Záznamy v pořadí řádků.
    """
    for _, line in record_lines(path):
        yield json.loads(line)


def plan_header(workdir: Path) -> Record:
    """Načte první řádek atomicky zapsaného plánu.

    Returns:
        Hlavička plánu.
    """
    with (workdir / REQUESTS).open(encoding="utf-8") as stream:
        return json.loads(stream.readline())


def plan_requests(workdir: Path) -> Iterator[Record]:
    """Čte požadavky včetně posledního řádku bez LF.

    Yields:
        Požadavky v pořadí plánu.
    """
    with (workdir / REQUESTS).open(encoding="utf-8") as stream:
        next(stream)
        for line in stream:
            if line.strip():
                yield json.loads(line)


def shard_file(workdir: Path, name: str, shard: int, shards: int) -> Path:
    """Určí vlastní soubor shardu, pro jeden shard zachová původní jméno.

    Returns:
        Cesta souboru v pracovním adresáři.
    """
    path = workdir / name
    return (
        path
        if shards == 1
        else path.with_name(f"{path.stem}.{shard}-of-{shards}{path.suffix}")
    )


def record_files(workdir: Path, name: str) -> list[Path]:
    """Najde původní soubor i seřazené soubory všech shardů.

    Returns:
        Existující soubory v pořadí čtení.
    """
    path = workdir / name
    return ([path] if path.exists() else []) + sorted(
        workdir.glob(f"{path.stem}.*-of-*{path.suffix}")
    )


def done_keys(workdir: Path) -> set[str]:
    """Najde hotové klíče ve všech úplných výstupních záznamech.

    Returns:
        Množina klíčů z původního souboru i všech shardů.
    """
    return {
        record["key"]
        for path in record_files(workdir, OUTPUTS)
        for record in read_records(path)
    }


def shard_of(key: str, shards: int) -> int:
    """Určí shard klíče podle jeho hexadecimální hodnoty.

    Returns:
        Index shardu od nuly.
    """
    return int(key, 16) % shards


def at_least(minimum: int) -> Callable[[str], int]:
    """Vytvoří validátor dolní meze celočíselné volby.

    Returns:
        Převod řetězce na celé číslo alespoň dané meze.
    """

    def parse(value: str) -> int:
        number = int(value)
        if number < minimum:
            msg = f"Hodnota musí být alespoň {minimum}."
            raise argparse.ArgumentTypeError(msg)
        return number

    return parse


@contextmanager
def atomic_path(path: Path) -> Generator[Path]:
    """Zpřístupní soubor až po dokončení zápisu.

    Yields:
        Cesta dočasného souboru.
    """
    temporary = path.with_suffix(path.suffix + ".tmp")
    # Přerušený zápis nesmí vystavit zkrácený soubor jako hotový.
    try:
        yield temporary
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
