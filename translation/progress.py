# /// script
# requires-python = ">=3.13"
#
# [tool.ty.environment]
# extra-paths = ["."]
# ///
"""Vypíše stav překladu po shardech, jen počty klíčů, takže výstup smí do chatu."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from records import LOG_FORMAT, REQUESTS, at_least, done_keys, shard_of

logger = logging.getLogger(__name__)


def main() -> int:
    """Spočítá hotové a zbývající jedinečné klíče plánu po shardech.

    Returns:
        1, dokud některý klíč zbývá, jinak 0.
    """
    logging.basicConfig(format=LOG_FORMAT)
    logger.setLevel(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=Path("build/translation"))
    parser.add_argument("--shards", type=at_least(1), default=1)
    args = parser.parse_args()
    plan = json.loads((args.workdir / REQUESTS).read_bytes())
    keys = {request["key"] for request in plan["requests"]}
    total = Counter(shard_of(key, args.shards) for key in keys)
    finished = Counter(
        shard_of(key, args.shards) for key in keys & done_keys(args.workdir)
    )
    for shard in range(args.shards):
        logger.info(
            "Shard %d z %d: hotovo %d z %d klíčů, zbývá %d.",
            shard,
            args.shards,
            finished[shard],
            total[shard],
            total[shard] - finished[shard],
        )
    done = finished.total()
    pending = len(keys) - done
    logger.info("Celkem: hotovo %d z %d klíčů, zbývá %d.", done, len(keys), pending)
    return int(pending > 0)


if __name__ == "__main__":
    raise SystemExit(main())
