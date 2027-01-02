"""Krok Snakemake: tabulka kvality a nákladů řádků matice."""

from pathlib import Path

from mediparse.entrypoints.pareto_table import ParetoTablePaths, main

raise SystemExit(
    main(
        paths=ParetoTablePaths.of(
            dict(snakemake.input.items()),
            dict(snakemake.output.items()),
            rows=dict(snakemake.params.rows),
            refinements={
                row: Path(path) for row, path in snakemake.params.refinements.items()
            },
            cpu_rows=frozenset(snakemake.params.cpu_rows),
            folds=tuple(snakemake.params.folds),
        ),
        log=Path(snakemake.log[0]),
    )
)
