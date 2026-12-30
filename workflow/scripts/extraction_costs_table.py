"""Krok Snakemake: veřejná tabulka nákladů cest extrakce."""

from pathlib import Path

from mediparse.entrypoints.extraction_costs import main_table

raise SystemExit(
    main_table(
        costs=tuple(Path(path) for path in snakemake.input.costs),
        cost_model=Path(snakemake.input.cost_model),
        output=Path(snakemake.output.costs),
        log=Path(snakemake.log[0]),
    )
)
