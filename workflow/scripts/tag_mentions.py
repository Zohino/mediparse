"""Krok Snakemake: označení jednoho dílu kohorty modelem NER."""

from pathlib import Path

from mediparse.entrypoints.mention_tagging import ShardPaths, main_shard

paths = ShardPaths(
    cohort=Path(snakemake.input.cohort),
    config=Path(snakemake.input.config),
    mentions=Path(snakemake.output[0]),
)
raise SystemExit(
    main_shard(
        paths=paths,
        model=snakemake.wildcards.model,
        scatteritem=snakemake.wildcards.scatteritem,
        log=Path(snakemake.log[0]),
    )
)
