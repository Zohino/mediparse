"""Krok Snakemake: veřejný výklad slovního NB-SVM."""

from pathlib import Path

from mediparse.entrypoints.feature_importance import FeatureImportancePaths, main

raise SystemExit(
    main(
        paths=FeatureImportancePaths.of(
            dict(snakemake.input.items()), dict(snakemake.output.items())
        ),
        log=Path(snakemake.log[0]),
    )
)
