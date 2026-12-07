"""Krok Snakemake: tabulka běhů z metrik a manifestů evaluace."""

from pathlib import Path

from mediparse.entrypoints.run_table import RunTablePaths, main

raise SystemExit(
    main(
        paths=RunTablePaths(
            metrics=tuple(Path(p) for p in snakemake.input.metrics),
            evaluations=tuple(Path(p) for p in snakemake.input.evaluations),
            output=Path(snakemake.output[0]),
        ),
        log=Path(snakemake.log[0]),
    )
)
