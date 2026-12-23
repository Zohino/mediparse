"""Krok Snakemake: měření asertace na zvolené části externí sady."""

from pathlib import Path

from mediparse.entrypoints.assertion_evaluation import AssertionEvaluationPaths, main

paths = AssertionEvaluationPaths(
    notes=Path(snakemake.input.notes),
    labels=Path(snakemake.input.labels),
    rules=Path(snakemake.input.rules),
    config=Path(snakemake.input.config),
    mentions=Path(snakemake.output.mentions),
    manifest=Path(snakemake.output.manifest),
)

raise SystemExit(
    main(paths=paths, part=snakemake.wildcards.part, log=Path(snakemake.log[0]))
)
