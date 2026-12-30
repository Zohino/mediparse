"""Krok Snakemake: složení nálezů a veřejných agregátů."""

from pathlib import Path

from mediparse.entrypoints.mention_tagging import AssemblyPaths, main_assembly

paths = AssemblyPaths(
    cohort=Path(snakemake.input.cohort),
    config=Path(snakemake.input.config),
    parts=tuple(Path(p) for p in snakemake.input.parts),
    mentions=Path(snakemake.output.mentions),
    manifest=Path(snakemake.output.manifest),
)
raise SystemExit(
    main_assembly(
        paths=paths, model=snakemake.wildcards.model, log=Path(snakemake.log[0])
    )
)
