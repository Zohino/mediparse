"""Krok Snakemake: extrakce entit zpráv a veřejné součty."""

from pathlib import Path

from mediparse.entrypoints.entity_extraction import EntityExtractionPaths, main

paths = EntityExtractionPaths(
    cohort=Path(snakemake.input.cohort),
    mentions=Path(p) if (p := snakemake.input.get("mentions")) else None,
    mentions_manifest=Path(p)
    if (p := snakemake.input.get("mentions_manifest"))
    else None,
    terms=Path(snakemake.input.terms),
    candidates=Path(snakemake.input.candidates),
    lexicon=Path(snakemake.input.lexicon),
    categories=Path(snakemake.input.categories),
    selection=Path(snakemake.input.selection),
    assertion=Path(snakemake.input.assertion),
    slots=Path(snakemake.output.slots),
    manifest=Path(snakemake.output.manifest),
)

code = main(paths=paths, log=Path(snakemake.log[0]), strip=snakemake.params.strip)
raise SystemExit(code)
