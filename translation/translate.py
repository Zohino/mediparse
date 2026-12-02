"""Přeloží požadavky z prepare.py modelem ve vLLM a po přerušení naváže podle klíčů.

Skript nezná zprávy ani jazyky, jen klíče a ID tokenů promptu. Výstupy dávek
se připisují; po přerušení se useknutý konec odřízne. Každý klíč se přeloží jen
jednou a nové spuštění doplní jen klíče, které ve výstupech ještě nejsou. Každé spuštění připíše do záznamu běhů GPU a verze knihoven, se kterými
překládalo, a každý výstup nese čas začátku běhu, který ho vytvořil.
Záznam běhu nese i čas načtení a paměť zařízení po načtení; batches.jsonl
obsahuje čas a tokeny jednotlivých dávek bez identifikátorů a textů.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import os
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from vllm import RequestOutput

REQUESTS: Final = "requests.json"
OUTPUTS: Final = "outputs.jsonl"
RUNS: Final = "runs.jsonl"
BATCHES: Final = "batches.jsonl"
BATCH: Final = 25
MIN_MEMORY_GB: Final = 70
LOG_FORMAT: Final = "%(asctime)s %(levelname)s %(message)s"

logger = logging.getLogger(__name__)

type Record = dict[str, Any]


def main() -> int:
    """Přeloží požadavky, které ještě nemají výstup, případně jen vybrané.

    Returns:
        0, když má výstup každý vybraný požadavek.
    """
    logging.basicConfig(format=LOG_FORMAT)
    logger.setLevel(logging.INFO)
    args = _parser().parse_args()
    raw = (args.workdir / REQUESTS).read_bytes()
    plan = json.loads(raw)
    for name in (OUTPUTS, RUNS, BATCHES):
        drop_torn_tail(args.workdir / name)
    done = {record["key"] for record in read_records(args.workdir / OUTPUTS)}
    selected: dict[str, Record] = {}
    for request in plan["requests"]:
        if request["key"] not in done and (not args.ids or request["id"] in args.ids):
            selected.setdefault(request["key"], request)
    pending = list(selected.values())
    logger.info(
        "Požadavků %d, různých klíčů v plánu %d, k překladu %d.",
        len(plan["requests"]),
        len({request["key"] for request in plan["requests"]}),
        len(pending),
    )
    if not pending:
        return 0
    run = _run(hashlib.sha256(raw).hexdigest(), _checked_gpu())
    runs = args.workdir / RUNS
    start = time.perf_counter()
    llm = LLM(
        model=plan["model"],
        revision=plan["revision"],
        tokenizer_revision=plan["revision"],
        dtype=plan["dtype"],
        max_model_len=plan["max_model_len"],
        seed=0,
        limit_mm_per_prompt={"image": 0},
    )
    run = {**run, "batch": args.batch, **load_metrics(llm, time.perf_counter() - start)}
    _append(runs, [run])
    translated = 0
    for batch in itertools.batched(pending, args.batch, strict=False):
        start = time.perf_counter()
        records, results = _translate(llm, plan, batch, run["started"])
        _append(args.workdir / OUTPUTS, records)
        record = batch_record(
            batch, results, run["started"], time.perf_counter() - start
        )
        _append(args.workdir / BATCHES, [record])
        translated += len(batch)
        logger.info("Přeloženo %d z %d.", translated, len(pending))
    return 0


def load_metrics(llm: LLM, seconds: float) -> Record:
    """Změří paměť zařízení a přečte kapacitu cache a limity plánovače.

    Returns:
        Čas načtení, paměť v GB a konfigurace enginu.
    """
    # vLLM alokuje paměť předem, takže hodnota po načtení je špička běhu.
    free, total = torch.cuda.mem_get_info()
    config = llm.llm_engine.vllm_config
    return {
        "loaded_seconds": round(seconds, 3),
        "memory_used_gb": round((total - free) / 10**9, 1),
        "kv_cache_tokens": config.cache_config.kv_cache_size_tokens,
        "kv_cache_max_concurrency": config.cache_config.kv_cache_max_concurrency,
        "max_num_seqs": config.scheduler_config.max_num_seqs,
        "max_num_batched_tokens": config.scheduler_config.max_num_batched_tokens,
    }


def batch_record(
    batch: Sequence[Record], results: Sequence[RequestOutput], run: str, seconds: float
) -> Record:
    """Sečte tokeny a zkrácené výstupy dávky bez identifikátorů.

    Returns:
        Agregát dávky s odkazem na běh.
    """
    return {
        "run": run,
        "requests": len(batch),
        "seconds": seconds,
        "prompt_tokens": sum(len(request["prompt_token_ids"]) for request in batch),
        "output_tokens": sum(len(result.outputs[0].token_ids) for result in results),
        "truncated": sum(
            result.outputs[0].finish_reason == "length" for result in results
        ),
    }


def _checked_gpu() -> Record:
    if not torch.cuda.is_available():
        logger.error("Překlad potřebuje GPU s CUDA a žádnou nevidí.")
        raise SystemExit(1)
    gpu = torch.cuda.get_device_properties(0)
    memory = gpu.total_memory / 10**9
    if memory < MIN_MEMORY_GB:
        logger.error(
            "GPU %s má %.0f GB, model potřebuje aspoň %d GB.",
            gpu.name,
            memory,
            MIN_MEMORY_GB,
        )
        raise SystemExit(1)
    return {
        "gpu": gpu.name,
        "memory_gb": round(memory, 1),
        "capability": f"{gpu.major}.{gpu.minor}",
    }


def _run(requests_sha256: str, gpu: Record) -> Record:
    return {
        "started": datetime.now(UTC).isoformat(timespec="microseconds"),
        "requests_sha256": requests_sha256,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        **gpu,
        "cuda": torch.version.cuda,
        "packages": {name: version(name) for name in ("vllm", "torch", "transformers")},
    }


def _translate(
    llm: LLM, plan: Mapping[str, Any], batch: Sequence[Record], run: str
) -> tuple[list[Record], list[RequestOutput]]:
    prompts = [
        TokensPrompt(prompt_token_ids=request["prompt_token_ids"]) for request in batch
    ]
    sampling = [
        SamplingParams(
            **plan["decoding"],
            max_tokens=plan["max_model_len"] - len(request["prompt_token_ids"]),
        )
        for request in batch
    ]
    results = llm.generate(prompts, sampling, use_tqdm=False)
    return [
        _output(request, result, run)
        for request, result in zip(batch, results, strict=True)
    ], results


def _output(request: Record, result: RequestOutput, run: str) -> Record:
    completion = result.outputs[0]
    return {
        "key": request["key"],
        "id": request["id"],
        "run": run,
        "text": completion.text,
        "finish_reason": completion.finish_reason,
        "output_tokens": len(completion.token_ids),
    }


def read_records(path: Path) -> list[Record]:
    """Načte záznamy JSON Lines a přeskočí prázdné řádky.

    Returns:
        Záznamy v pořadí řádků, nebo prázdný seznam, když soubor neexistuje.
    """
    if not path.exists():
        return []
    # splitlines() láme i na U+0085 a U+2028, které _append s ensure_ascii=False
    # nechá v řetězci nezakódované; JSON Lines se dělí jen na LF.
    lines = path.read_text(encoding="utf-8").split("\n")
    return [json.loads(line) for line in lines if line.strip()]


def drop_torn_tail(path: Path) -> None:
    """Odřízne neúplný poslední řádek po přerušeném zápisu."""
    if not path.exists():
        return
    # Append po pádu může nechat půlřádek, který rozbije čtení i další zápis.
    data = path.read_bytes()
    end = data.rfind(b"\n") + 1
    if end < len(data):
        logger.warning(
            "%s končí neúplným záznamem po přerušeném zápisu, odříznuto %d bajtů.",
            path.name,
            len(data) - end,
        )
        with path.open("r+b") as file:
            file.truncate(end)


def _append(path: Path, records: Iterable[Record]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(
            "".join(f"{json.dumps(record, ensure_ascii=False)}\n" for record in records)
        )
        file.flush()
        # Pracovní adresář je na síťovém úložišti; zápis má přežít pád GPU uzlu.
        os.fsync(file.fileno())


def _positive_batch(value: str) -> int:
    batch = int(value)
    if batch < 1:
        msg = "Velikost dávky musí být kladná."
        raise argparse.ArgumentTypeError(msg)
    return batch


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch",
        type=_positive_batch,
        default=BATCH,
        help="počet požadavků v jednom volání vLLM a mezi zápisy výstupů",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("build/translation"),
        help=f"adresář s {REQUESTS}, kam se zapíšou {OUTPUTS}, {RUNS} a {BATCHES}",
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        help="přeloží jen požadavky s těmito ID, třeba v sondě",
    )
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
