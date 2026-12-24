"""Krok Snakemake: extrakce pohlaví z preambule a souhrn souladu."""

from pathlib import Path

from mediparse.entrypoints.sex_extraction import SexExtractionPaths, main

paths = SexExtractionPaths(
    cohort=Path(snakemake.input.cohort),
    patients=Path(snakemake.input.patients),
    lexicon=Path(snakemake.input.lexicon),
    manifest=Path(snakemake.output.manifest),
)

raise SystemExit(main(paths=paths, log=Path(snakemake.log[0])))
