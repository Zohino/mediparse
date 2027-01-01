"""Krok Snakemake: skórování validačních pacientů."""

from pathlib import Path

from mediparse.entrypoints.validation_scoring import ValidationScoringPaths, main

raise SystemExit(
    main(
        paths=ValidationScoringPaths.of(
            dict(snakemake.input.items()), dict(snakemake.output.items())
        ),
        device=snakemake.params.device,
        log=Path(snakemake.log[0]),
    )
)
