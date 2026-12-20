"""Krok Snakemake: uložený model nad odloženými zprávami."""

from pathlib import Path

from mediparse.entrypoints.model_inference import InferencePaths, main

paths = InferencePaths.of(dict(snakemake.input.items()), dict(snakemake.output.items()))

raise SystemExit(
    main(
        paths=paths,
        threads=snakemake.threads,
        device=snakemake.params.device,
        log=Path(snakemake.log[0]),
    )
)
