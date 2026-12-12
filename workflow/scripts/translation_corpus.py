"""Krok Snakemake: ověření provenance českého korpusu."""

from pathlib import Path

from mediparse.entrypoints.translation_corpus import TranslationCorpusPaths, main

paths = TranslationCorpusPaths(
    workdir=Path(snakemake.input.requests).parent,
    source=Path(snakemake.input.source),
    target=Path(snakemake.input.target),
    out=Path(snakemake.output[0]),
)
raise SystemExit(main(paths=paths, log=Path(snakemake.log[0])))
