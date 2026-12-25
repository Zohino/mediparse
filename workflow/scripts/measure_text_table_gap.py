"""Krok Snakemake: veřejné agregáty nesouladu textu a tabulky."""

from pathlib import Path

from mediparse.entrypoints.text_table_gap import TextTableGapPaths, main

paths = TextTableGapPaths(
    slots=Path(snakemake.input.slots),
    reference=Path(snakemake.input.reference),
    slots_manifest=Path(snakemake.input.slots_manifest),
    reference_manifest=Path(snakemake.input.reference_manifest),
    lexicon=Path(snakemake.input.lexicon),
    categories=Path(snakemake.input.categories),
    selection=Path(snakemake.input.selection),
    manifest=Path(snakemake.output.manifest),
)

raise SystemExit(main(paths=paths, log=Path(snakemake.log[0])))
