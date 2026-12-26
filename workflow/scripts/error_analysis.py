"""Krok Snakemake: rozklad klasifikace podle zmínek a variant názvů."""

from pathlib import Path

from mediparse.entrypoints.error_analysis import ErrorAnalysisPaths, main

paths = ErrorAnalysisPaths(
    predictions=tuple(Path(path) for path in snakemake.input.predictions),
    metrics=tuple(Path(path) for path in snakemake.input.metrics),
    evaluations=tuple(Path(path) for path in snakemake.input.evaluations),
    folds=len(snakemake.params.folds),
    cohort=Path(snakemake.input.cohort),
    terms=Path(snakemake.input.terms),
    candidates=Path(snakemake.input.candidates),
    lexicon=Path(snakemake.input.lexicon),
    assertion=Path(snakemake.input.assertion),
    mentions=Path(snakemake.output.mentions),
    variants=Path(snakemake.output.variants),
    examples=Path(snakemake.output.examples),
    manifest=Path(snakemake.output.manifest),
)

raise SystemExit(main(paths=paths, log=Path(snakemake.log[0])))
