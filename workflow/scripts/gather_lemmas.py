"""Krok Snakemake: složení dílů lemmatizace s manifestem."""

from pathlib import Path

from mediparse.entrypoints.note_lemmatization import (
    AssemblyPaths,
    main_assembly,
)

paths = AssemblyPaths(
    cohort=Path(snakemake.input.cohort),
    tagger=Path(snakemake.input.tagger),
    parts=tuple(Path(p) for p in snakemake.input.parts),
    lemmas=Path(snakemake.output.lemmas),
    manifest=Path(snakemake.output.manifest),
)
raise SystemExit(
    main_assembly(
        paths=paths,
        language=snakemake.wildcards.language,
        log=Path(snakemake.log[0]),
    )
)
