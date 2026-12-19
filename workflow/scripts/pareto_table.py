"""Krok Snakemake: tabulka kvality a nákladů řádků matice."""

from pathlib import Path

from mediparse.entrypoints.pareto_table import ParetoTablePaths, main

raise SystemExit(
    main(
        paths=ParetoTablePaths(
            experiment=Path(snakemake.output[0]).parent,
            results=Path("results"),
            rows=dict(snakemake.params.rows),
            folds=tuple(snakemake.params.folds),
            cost_model=Path(snakemake.input.cost_model),
            rule=Path(snakemake.input.rule),
            output=Path(snakemake.output[0]),
        ),
        log=Path(snakemake.log[0]),
    )
)
