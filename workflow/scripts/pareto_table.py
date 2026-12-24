"""Krok Snakemake: tabulka kvality a nákladů řádků matice."""

from pathlib import Path

from mediparse.entrypoints.pareto_table import ParetoTablePaths, main

raise SystemExit(
    main(
        paths=ParetoTablePaths(
            experiment=Path(snakemake.output.pareto).parent,
            results=Path("results"),
            rows=dict(snakemake.params.rows),
            cpu_rows=frozenset(snakemake.params.cpu_rows),
            folds=tuple(snakemake.params.folds),
            cost_model=Path(snakemake.input.cost_model),
            protocol=Path(snakemake.input.protocol),
            output=Path(snakemake.output.pareto),
            cost_folds=Path(snakemake.output.cost_folds),
            cost_comparisons=Path(snakemake.output.cost_comparisons),
        ),
        log=Path(snakemake.log[0]),
    )
)
