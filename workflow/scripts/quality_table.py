"""Krok Snakemake: párové intervaly kvality modelů."""

from pathlib import Path

from mediparse.entrypoints.quality_table import QualityTablePaths, main

raise SystemExit(
    main(
        paths=QualityTablePaths(
            predictions=tuple(Path(path) for path in snakemake.input.predictions),
            folds=len(snakemake.params.folds),
            metrics=tuple(Path(path) for path in snakemake.input.metrics),
            evaluations=tuple(Path(path) for path in snakemake.input.evaluations),
            cohort=Path(snakemake.input.cohort),
            plan=Path(snakemake.input.plan),
            output=Path(snakemake.output.quality),
            manifest=Path(snakemake.output.manifest),
        ),
        log=Path(snakemake.log[0]),
    )
)
