"""Pracovní adresář překladu pro testy: požadavky, běhy a výstupy ve tvaru, jaký píše translation/."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

REVISION: Final = "d" * 40
PROBE_START: Final = "2026-10-06T19:06:45.188215+00:00"
FIRST_START: Final = "2026-10-06T19:21:27.202468+00:00"
LAST_START: Final = "2026-10-07T17:21:12.787980+00:00"

type Record = dict[str, object]


def sha256_text(text: str) -> str:
    """SHA-256 textu v UTF-8.

    Returns:
        Hexadecimální otisk.
    """
    return hashlib.sha256(text.encode()).hexdigest()


def request(
    note_id: str, key: str, source: str, request_id: str | None = None
) -> Record:
    """Požadavek překladu jedné části zprávy s pevnými syntetickými tokeny zadání.

    Returns:
        Záznam požadavku.
    """
    return {
        "id": request_id or note_id,
        "note_id": note_id,
        "key": key,
        "source_sha256": sha256_text(source),
        "prompt_token_ids": [2, 105],
    }


def run_base(started: str, requests_sha256: str) -> Record:
    """Sestaví původní záznam běhu bez metrik pilotu.

    Returns:
        Identita běhu a konfigurace prostředí překladu.
    """
    return {
        "started": started,
        "requests_sha256": requests_sha256,
        "script_sha256": "5" * 64,
        "gpu": "NVIDIA A40",
        "memory_gb": 47.7,
        "capability": "8.6",
        "cuda": "13.0",
        "packages": {"vllm": "0.30.0"},
    }


# Parametry odpovídají nezávislým polím záznamu producenta.
def run_line(  # ruff: ignore[too-many-arguments]
    started: str,
    requests_sha256: str,
    *,
    batch: int = 25,
    filling: str = "fixed",
    loaded_seconds: float = 300.0,
    memory_used_gb: float = 85.2,
    kv_cache_tokens: int | None = 120000,
    kv_cache_max_concurrency: float | None = 58.6,
    max_num_seqs: int = 1024,
    max_num_batched_tokens: int = 16384,
    gpu: str = "NVIDIA A40",
) -> Record:
    """Řádek runs.jsonl včetně polí, která provenance nenese.

    Returns:
        Záznam běhu.
    """
    return {
        **run_base(started, requests_sha256),
        "gpu": gpu,
        "batch": batch,
        "filling": filling,
        "loaded_seconds": loaded_seconds,
        "memory_used_gb": memory_used_gb,
        "kv_cache_tokens": kv_cache_tokens,
        "kv_cache_max_concurrency": kv_cache_max_concurrency,
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": max_num_batched_tokens,
    }


# Pole dávky se při testování invariantů mění nezávisle.
def batch_line(  # ruff: ignore[too-many-arguments]
    run: str,
    requests: int,
    seconds: float = 1.0,
    prompt_tokens: int = 10,
    output_tokens: int = 20,
    *,
    truncated: int = 0,
) -> Record:
    """Sestaví řádek batches.jsonl bez identifikátorů zpráv.

    Returns:
        Agregát dávky.
    """
    return {
        "run": run,
        "requests": requests,
        "seconds": seconds,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "truncated": truncated,
    }


def output(key: str, text: str, started: str) -> Record:
    """Řádek outputs.jsonl.

    Returns:
        Záznam výstupu.
    """
    return {
        "key": key,
        "id": key,
        "run": started,
        "text": text,
        "finish_reason": "stop",
        "output_tokens": 3,
    }


# Každý soubor pracovního adresáře má vlastní vstup fixture.
def write_workdir(  # ruff: ignore[too-many-arguments]
    root: Path,
    requests: Sequence[Record],
    runs: Sequence[Record],
    outputs: Sequence[Record],
    masking: str | None = "[[n]]",
    *,
    batches: Sequence[Record] | None = None,
    markers: Mapping[str, int] | None = None,
    content_chars: Mapping[str, int] | None = None,
    mid_section: Mapping[str, bool] | None = None,
) -> str:
    """Zapíše requests.jsonl, runs.jsonl a outputs.jsonl.

    Args:
        root: Cílový adresář.
        requests: Požadavky.
        runs: Běhy.
        outputs: Výstupy.
        masking: Hodnota ``masking`` v hlavičce; ``None`` pole vynechá jako starý plán.
        batches: Volitelné agregáty dávek pro pilot.
        markers: Počty značek částí; výchozí počet je nula.
        content_chars: Obsah částí; výchozí počet je jedna.
        mid_section: Příznaky přeseknutí sekce; výchozí je false.

    Returns:
        SHA-256 zapsaného requests.jsonl.
    """
    root.mkdir(parents=True, exist_ok=True)
    plan: dict[str, object] = {
        "model": "google/translategemma-12b-it",
        "revision": REVISION,
        "dtype": "bfloat16",
        "window": 2048,
        "max_model_len": 2048,
        "splitting": {
            "lexicon_sha256": "0" * 64,
            "split_ratio": 2.2,
        },
        "decoding": {"temperature": 0.0, "stop_token_ids": [1, 106]},
    }
    if masking is not None:
        plan["masking"] = masking
    content = json.dumps(plan) + "\n"
    for item in requests:
        request_id = str(item["id"])
        content += (
            json.dumps({
                **item,
                "markers": (markers or {}).get(request_id, 0),
                "content_chars": (content_chars or {}).get(request_id, 1),
                "mid_section": (mid_section or {}).get(request_id, False),
            })
            + "\n"
        )
    (root / "requests.jsonl").write_text(content, encoding="utf-8")
    for name, records in (("runs.jsonl", runs), ("outputs.jsonl", outputs)):
        (root / name).write_text(
            "".join(f"{json.dumps(record)}\n" for record in records), encoding="utf-8"
        )
    if batches is not None:
        (root / "batches.jsonl").write_text(
            "".join(f"{json.dumps(record)}\n" for record in batches), encoding="utf-8"
        )
    return sha256_text(content)


def write_single_part_workdir(root: Path, notes: Mapping[str, tuple[str, str]]) -> str:
    """Pracovní adresář s jedním během a jednou částí na zprávu.

    Args:
        root: Cílový adresář.
        notes: note_id → dvojice anglický originál a text výstupu překladu.

    Returns:
        SHA-256 zapsaného requests.jsonl.
    """
    requests = [
        request(note_id, f"key-{note_id}", en) for note_id, (en, _) in notes.items()
    ]
    outputs = [
        output(f"key-{note_id}", cs, LAST_START) for note_id, (_, cs) in notes.items()
    ]
    return write_workdir(root, requests, [run_line(LAST_START, "0" * 64)], outputs)


def collect_argv(workdir: Path, source: Path, target: Path) -> list[str]:
    """Argumenty příkazové řádky translation/collect.py.

    Returns:
        ``sys.argv`` pro ``collect.main``.
    """
    return [
        "collect",
        "--workdir",
        str(workdir),
        "--source",
        str(source),
        "--target",
        str(target),
    ]


def key(n: int) -> str:
    """Zapíše číslo jako 64 hex znaků, pro něž platí ``int(key(n), 16) == n``.

    Returns:
        Klíč ručního orákula.
    """
    return f"{n:064x}"


def write_part_facts(
    root: Path,
    markers: Mapping[str, int],
    content_chars: Mapping[str, int] | None = None,
) -> None:
    """Zapíše fakta o značkách a obsahu částí svázaná s bajty plánu."""
    (root / "parts.json").write_text(
        json.dumps({
            "requests_sha256": hashlib.sha256(
                (root / "requests.json").read_bytes()
            ).hexdigest(),
            "parts": {
                key: {
                    "markers": count,
                    "content_chars": content_chars.get(key, 1)
                    if content_chars is not None
                    else 1,
                }
                for key, count in markers.items()
            },
        }),
        encoding="utf-8",
    )


def spoil_part_facts(
    root: Path, how: Literal["missing", "digest", "ids", "zero_content"]
) -> None:
    """Poškodí fakta částí pro ověření chybějících, cizích či nulových údajů."""
    path = root / "parts.json"
    if how == "missing":
        path.unlink()
        return
    facts = json.loads(path.read_text(encoding="utf-8"))
    if how == "digest":
        facts["requests_sha256"] = "0" * 64
    elif how == "zero_content":
        next(iter(facts["parts"].values()))["content_chars"] = 0
    else:
        facts["parts"].pop(next(iter(facts["parts"])))
    path.write_text(json.dumps(facts), encoding="utf-8")


def write_large_plan(root: Path, *, output_text: str = "Český překlad.") -> None:
    """Zapíše dvacet zpráv po sto tisících nesdílených tokenech.

    Args:
        root: Pracovní adresář se zdroji v podadresáři en.
        output_text: Text každého výstupu, který může přesáhnout paměťový práh.
    """
    write_workdir(root, [], [], [])
    source = root / "en"
    source.mkdir()
    tokens = [1000 + (i * 7919) % 200_000 for i in range(100_000)]
    with (
        (root / "requests.jsonl").open("a", encoding="utf-8") as plan,
        (root / "outputs.jsonl").open("w", encoding="utf-8") as outputs,
    ):
        for number in range(20):
            note_id = f"n{number}"
            (source / f"{note_id}.txt").write_text("syntetika", encoding="utf-8")
            plan.write(
                json.dumps({
                    **request(note_id, key(number), "syntetika"),
                    "prompt_token_ids": tokens,
                    "markers": 0,
                    "content_chars": 1,
                    "mid_section": False,
                })
                + "\n"
            )
            outputs.write(
                json.dumps(
                    output(key(number), output_text, LAST_START), ensure_ascii=False
                )
                + "\n"
            )
