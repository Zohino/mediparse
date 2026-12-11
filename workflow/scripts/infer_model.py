"""Krok Snakemake: uložený model nad odloženými zprávami."""

from pathlib import Path

from mediparse.entrypoints.model_inference import InferencePaths, main

paths = InferencePaths(
    cohort=Path(snakemake.input.cohort),
    lemmas=Path(snakemake.input.lemmas),
    manifest=Path(snakemake.input.manifest),
    lexicon=Path(snakemake.input.lexicon),
    model=Path(snakemake.input.model),
    predictions=Path(snakemake.input.predictions),
    inference=Path(snakemake.output.inference),
    costs=Path(snakemake.output.costs),
)

raise SystemExit(
    main(paths=paths, threads=snakemake.threads, log=Path(snakemake.log[0]))
)
