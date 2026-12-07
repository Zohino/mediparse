"""Krok Snakemake: metriky z predikcí odložených zpráv."""

from pathlib import Path

from mediparse.entrypoints.model_evaluation import EvaluationPaths, main

paths = EvaluationPaths(
    predictions=tuple(Path(p) for p in snakemake.input.predictions),
    cohort=Path(snakemake.input.cohort),
    split=Path(snakemake.input.split),
    training_manifests=tuple(Path(p) for p in snakemake.input.training_manifests),
    metrics=Path(snakemake.output.metrics),
    manifest=Path(snakemake.output.manifest),
)

raise SystemExit(main(paths=paths, log=Path(snakemake.log[0])))
