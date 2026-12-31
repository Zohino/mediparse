"""Krok Snakemake: četnosti úseků modelu mimo slovník."""

from pathlib import Path

from mediparse.entrypoints.unlinked_expressions import UnlinkedExpressionsPaths, main

paths = UnlinkedExpressionsPaths(
    cohort=Path(snakemake.input.cohort),
    mentions=Path(snakemake.input.mentions),
    mentions_manifest=Path(snakemake.input.mentions_manifest),
    slots_manifest=Path(snakemake.input.slots_manifest),
    terms=Path(snakemake.input.terms),
    candidates=Path(snakemake.input.candidates),
    all_expressions=Path(snakemake.output.all_expressions),
    expressions=Path(snakemake.output.expressions),
    manifest=Path(snakemake.output.manifest),
)

raise SystemExit(main(paths=paths, log=Path(snakemake.log[0])))
