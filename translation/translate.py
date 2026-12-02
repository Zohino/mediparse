"""Přeloží požadavky z prepare.py modelem ve vLLM, volitelně po shardech.

Skript zná jen klíče a ID tokenů promptu. Shard vybírá klíče podle zbytku
po dělení jejich hexadecimální hodnoty počtem shardů. Hotové klíče čte ze všech
výstupních souborů, zapisuje jen do vlastních souborů shardu. Výhradní zámek
brání souběžnému běhu stejného shardu. Pod zámkem odřízne vlastní useknuté konce
a připisuje výstupy dávek; jediný shard zachovává původní jména souborů.
Záznam běhu nese GPU, verze knihoven, čas načtení a paměť zařízení; každý výstup
odkazuje časem na svůj běh. Záznamy dávek obsahují čas a počty tokenů bez textů
a identifikátorů zpráv. Engine se plní po pevných dávkách nebo průběžně
do stejného stropu; hotové výstupy se zapisují po skupinách velikosti dávky.
"""

from __future__ import annotations

import argparse
import fcntl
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
from records import (
    BATCHES,
    OUTPUTS,
    REQUESTS,
    RUNS,
    Record,
    read_records,
    record_files,
    shard_file,
)
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.sampling_params import RequestOutputKind

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    from vllm import RequestOutput
    from vllm.v1.engine.llm_engine import LLMEngine

FILLINGS: Final = ("fixed", "continuous")
BATCH: Final = 25
MIN_MEMORY_GB: Final = 70
LOG_FORMAT: Final = "%(asctime)s %(levelname)s %(message)s"

logger = logging.getLogger(__name__)


def main() -> int:
    """Přeloží chybějící klíče vybraného shardu pod výhradním zámkem.

    Returns:
        0, když má výstup každý vybraný požadavek, 1 při obsazeném shardu.
    """
    logging.basicConfig(format=LOG_FORMAT)
    logger.setLevel(logging.INFO)
    parser = _parser()
    args = parser.parse_args()
    if args.shard >= args.shards:
        parser.error("Index shardu musí být menší než počet shardů.")
    raw = (args.workdir / REQUESTS).read_bytes()
    plan = json.loads(raw)
    paths = {
        name: shard_file(args.workdir, name, args.shard, args.shards)
        for name in (OUTPUTS, RUNS, BATCHES)
    }
    with paths[OUTPUTS].open("a", encoding="utf-8") as file:
        # Opakované odeslání shardu nesmí míchat zápisy; flock zanikne i se smrtí procesu.
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # Obsazený shard je očekávané odmítnutí, proto stačí příčina bez tracebacku.
            logger.error(  # ruff: ignore[error-instead-of-exception]
                "Shard %d z %d už překládá jiný běh.",
                args.shard,
                args.shards,
            )
            return 1
        return _translate_pending(args, plan, raw, paths)


def _translate_pending(
    args: argparse.Namespace, plan: Record, raw: bytes, paths: Mapping[str, Path]
) -> int:
    for path in paths.values():
        drop_torn_tail(path)
    done = {
        record["key"]
        for path in record_files(args.workdir, OUTPUTS)
        for record in read_records(path)
    }
    selected: dict[str, Record] = {}
    for request in plan["requests"]:
        if (
            request["key"] not in done
            and (not args.ids or request["id"] in args.ids)
            and int(request["key"], 16) % args.shards == args.shard
        ):
            selected.setdefault(request["key"], request)
    pending = list(selected.values())
    logger.info(
        "Shard %d z %d: požadavků %d, různých klíčů v plánu %d, k překladu %d.",
        args.shard,
        args.shards,
        len(plan["requests"]),
        len({request["key"] for request in plan["requests"]}),
        len(pending),
    )
    if not pending:
        return 0
    run = _run(hashlib.sha256(raw).hexdigest(), _checked_gpu())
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
    run = {
        **run,
        "batch": args.batch,
        "filling": args.fill,
        **load_metrics(llm, time.perf_counter() - start),
    }
    _append(paths[RUNS], [run])
    translated = 0
    start = time.perf_counter()
    for finished in fill_engine(
        llm.llm_engine, plan, pending, args.batch, continuous=args.fill == "continuous"
    ):
        _append(
            paths[OUTPUTS],
            [_output(request, result, run["started"]) for request, result in finished],
        )
        seconds = time.perf_counter() - start
        _append(paths[BATCHES], [batch_record(finished, run["started"], seconds)])
        translated += len(finished)
        logger.info("Přeloženo %d z %d.", translated, len(pending))
        start = time.perf_counter()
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
    finished: Sequence[tuple[Record, RequestOutput]], run: str, seconds: float
) -> Record:
    """Sečte tokeny a zkrácené výstupy jedné zapsané skupiny bez identifikátorů.

    Returns:
        Agregát skupiny s odkazem na běh.
    """
    return {
        "run": run,
        "requests": len(finished),
        "seconds": seconds,
        "prompt_tokens": sum(
            len(request["prompt_token_ids"]) for request, _ in finished
        ),
        "output_tokens": sum(
            len(result.outputs[0].token_ids) for _, result in finished
        ),
        "truncated": sum(
            result.outputs[0].finish_reason == "length" for _, result in finished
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


def fill_engine(
    engine: LLMEngine,
    plan: Mapping[str, Any],
    pending: Sequence[Record],
    size: int,
    *,
    continuous: bool,
) -> Iterator[list[tuple[Record, RequestOutput]]]:
    """Doplňuje engine do stropu a vydává skupiny hotových požadavků.

    Yields:
        Hotové páry v pořadí dokončení; poslední skupina může být menší.
    """
    queue = iter(pending)
    running: dict[str, Record] = {}
    finished: list[tuple[Record, RequestOutput]] = []
    while True:
        if continuous or not running:
            for request in itertools.islice(queue, size - len(running)):
                # Holý TokensPrompt ve vLLM 0.30 varuje, ale renderuje stejně jako
                # generate; při upgradu předat výstup Renderer.render_cmpl.
                engine.add_request(
                    request["key"],
                    TokensPrompt(prompt_token_ids=request["prompt_token_ids"]),
                    _sampling(plan, request),
                )
                running[request["key"]] = request
        if not running:
            return
        finished += [
            (running.pop(output.request_id), output)
            for output in engine.step()
            if output.finished
        ]
        if finished and (len(finished) >= size or not running):
            yield finished
            finished = []


def _sampling(plan: Mapping[str, Any], request: Record) -> SamplingParams:
    # Bez FINAL_ONLY vrací step() kumulativní výstup každého běžícího požadavku
    # po každém kroku; hotové výstupy vybírá filtr finished.
    return SamplingParams(
        **plan["decoding"],
        max_tokens=plan["max_model_len"] - len(request["prompt_token_ids"]),
        output_kind=RequestOutputKind.FINAL_ONLY,
    )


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


def _at_least(minimum: int) -> Callable[[str], int]:
    def parse(value: str) -> int:
        number = int(value)
        if number < minimum:
            msg = f"Hodnota musí být alespoň {minimum}."
            raise argparse.ArgumentTypeError(msg)
        return number

    return parse


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch",
        type=_at_least(1),
        default=BATCH,
        help="strop požadavků v enginu a velikost skupiny zápisu",
    )
    parser.add_argument(
        "--fill",
        choices=FILLINGS,
        default="fixed",
        help="fixed doplňuje prázdný engine, continuous průběžně do stropu --batch",
    )
    parser.add_argument(
        "--shard",
        type=_at_least(0),
        default=0,
        help="index shardu od nuly; vybírá klíče s int(klíč, 16) %% počet == index",
    )
    parser.add_argument(
        "--shards", type=_at_least(1), default=1, help="počet shardů, výchozí 1"
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("build/translation"),
        help=(
            f"adresář s {REQUESTS}; hotové klíče čte ze všech výstupních souborů; "
            f"{OUTPUTS}, {RUNS} a {BATCHES} dostanou při více shardech index a počet"
        ),
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        help="přeloží jen požadavky s těmito ID, třeba v sondě",
    )
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
