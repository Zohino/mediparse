"""Krok Snakemake: lemmatizace souvislého dílu kohorty."""

from pathlib import Path

from mediparse.entrypoints.note_lemmatization import (
    ShardPaths,
    main_shard,
)

paths = ShardPaths(
    cohort=Path(snakemake.input.cohort),
    translation=Path(p) if (p := snakemake.input.get("translation")) else None,
    lemmas=Path(snakemake.output[0]),
)
raise SystemExit(
    main_shard(
        paths=paths,
        language=snakemake.wildcards.language,
        scatteritem=snakemake.wildcards.scatteritem,
        log=Path(snakemake.log[0]),
    )
)
