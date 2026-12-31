"""Krok Snakemake: samostatné měření celé cesty extrakce."""

from pathlib import Path

from mediparse.entrypoints.extraction_costs import ExtractionCostsPaths, main

paths = ExtractionCostsPaths.of(dict(snakemake.input.items()), snakemake.output.costs)

raise SystemExit(
    main(
        paths=paths,
        method=snakemake.wildcards.method,
        device=snakemake.wildcards.device,
        threads=snakemake.threads,
        log=Path(snakemake.log[0]),
    )
)
