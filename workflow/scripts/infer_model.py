"""Krok Snakemake: uložený model nad odloženými zprávami."""

from pathlib import Path

from mediparse.entrypoints.model_inference import InferencePaths, main

paths = InferencePaths(
    cohort=Path(snakemake.input.cohort),
    lemmas=Path(snakemake.input.lemmas),
    training_manifest=Path(snakemake.input.training_manifest),
    rule=Path(snakemake.input.rule),
    manifest=Path(snakemake.output.manifest),
    lexicon=Path(snakemake.input.lexicon),
    model=Path(snakemake.input.model),
    predictions=Path(snakemake.input.predictions),
    inference=Path(snakemake.output.inference),
    costs=Path(snakemake.output.costs),
)

raise SystemExit(
    main(
        paths=paths,
        threads=snakemake.threads,
        device=snakemake.params.device,
        log=Path(snakemake.log[0]),
    )
)
