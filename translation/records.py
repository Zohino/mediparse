"""Čte záznamy pracovního adresáře překladu."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from pathlib import Path

type Record = dict[str, Any]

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
