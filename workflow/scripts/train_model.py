"""Krok Snakemake: model a predikce odložených zpráv z kohorty."""

from pathlib import Path

from mediparse.entrypoints.model_training import TrainingPaths, main

paths = TrainingPaths.of(
    dict(snakemake.input.items()),
    dict(snakemake.output.items()),
    dict(snakemake.params.items()),
)
raise SystemExit(
    main(
        paths=paths,
        row_id=snakemake.wildcards.row,
        fold=int(snakemake.wildcards.fold),
        gpus=snakemake.resources.gpu,
        log=Path(snakemake.log[0]),
    )
)
