"""Krok Snakemake: doklady a veřejné příčiny chyb extrakce."""

from pathlib import Path

from mediparse.entrypoints.extraction_errors import ExtractionErrorsPaths, main

paths = ExtractionErrorsPaths(
    methods=tuple(snakemake.params.methods),
    slots=tuple(Path(p) for p in snakemake.input.slots),
    slots_manifests=tuple(Path(p) for p in snakemake.input.slots_manifests),
    **{
        name: Path(path)
        for name, path in snakemake.input.items()
        if name not in {"slots", "slots_manifests"}
    },
    **{name: Path(path) for name, path in snakemake.output.items()},
)

raise SystemExit(main(paths=paths, log=Path(snakemake.log[0])))
