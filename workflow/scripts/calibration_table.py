"""Krok Snakemake: veřejná kalibrace hlavních modelů."""

from pathlib import Path

from mediparse.entrypoints.calibration_table import CalibrationTablePaths, main

raise SystemExit(
    main(
        paths=CalibrationTablePaths(
            predictions=tuple(Path(path) for path in snakemake.input.predictions),
            folds=len(snakemake.params.folds),
            metrics=tuple(Path(path) for path in snakemake.input.metrics),
            evaluations=tuple(Path(path) for path in snakemake.input.evaluations),
            cohort=Path(snakemake.input.cohort),
            scores=tuple(map(Path, snakemake.input.scores)),
            validations=tuple(map(Path, snakemake.input.validations)),
            bins=Path(snakemake.output.bins),
            output=Path(snakemake.output.calibration),
            manifest=Path(snakemake.output.manifest),
        ),
        log=Path(snakemake.log[0]),
    )
)
