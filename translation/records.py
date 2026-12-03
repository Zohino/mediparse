"""Sdílí jazykový pár, formát pracovního adresáře, shard, log a validaci voleb."""

from __future__ import annotations

import argparse
import json
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

type Record = dict[str, Any]

LOG_FORMAT: Final = "%(asctime)s %(levelname)s %(message)s"

SOURCE_LANG: Final = "en"
TARGET_LANG: Final = "cs"

QUARANTINE: Final = "quarantine"
DEFECTS: Final = "defects.json"

PARTS: Final = "parts.json"
REQUESTS: Final = "requests.json"
OUTPUTS: Final = "outputs.jsonl"
RUNS: Final = "runs.jsonl"
BATCHES: Final = "batches.jsonl"


def read_records(path: Path) -> list[Record]:
    """Načte záznamy JSON Lines a přeskočí prázdné řádky.

    Returns:
        Záznamy v pořadí řádků, nebo prázdný seznam, když soubor neexistuje.
    """
    if not path.exists():
        return []
    # splitlines() láme i na U+0085 a U+2028, které _append s ensure_ascii=False
    # nechá v řetězci nezakódované; JSON Lines se dělí jen na LF.
    # Cizí shard se může právě zapisovat; čteme jen řádky ukončené LF.
    # Řežeme před dekódováním: useknutý vícebajtový znak není platné UTF-8.
    data = path.read_bytes()
    lines = data[: data.rfind(b"\n") + 1].decode("utf-8").split("\n")
    return [json.loads(line) for line in lines if line.strip()]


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
