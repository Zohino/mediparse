"""Krok Snakemake: lemmatizace souvislého dílu kohorty."""

from pathlib import Path

from mediparse.entrypoints.note_lemmatization import (
    ShardPaths,
    main_shard,
    shard_of,
)

paths = ShardPaths(
    cohort=Path(snakemake.input.cohort),
    tagger=Path(snakemake.input.tagger),
    lemmas=Path(snakemake.output[0]),
)
raise SystemExit(
    main_shard(
        paths=paths,
        language=snakemake.wildcards.language,
        shard=shard_of(snakemake.wildcards.scatteritem),
        log=Path(snakemake.log[0]),
    )
)
