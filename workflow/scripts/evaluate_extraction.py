"""Krok Snakemake: veřejné metriky a průniky cest extrakce."""

from pathlib import Path

from mediparse.entrypoints.extraction_evaluation import ExtractionEvaluationPaths, main

paths = ExtractionEvaluationPaths(
    methods=tuple(snakemake.params.methods),
    slots=tuple(Path(p) for p in snakemake.input.slots),
    reference=Path(snakemake.input.reference),
    slots_manifests=tuple(Path(p) for p in snakemake.input.slots_manifests),
    discharge=Path(snakemake.input.discharge),
    diagnoses=Path(snakemake.input.diagnoses),
    reference_manifest=Path(snakemake.input.reference_manifest),
    lexicon=Path(snakemake.input.lexicon),
    categories=Path(snakemake.input.categories),
    selection=Path(snakemake.input.selection),
    summary=Path(snakemake.output.summary),
    entities=Path(snakemake.output.entities),
    overlaps=Path(snakemake.output.overlaps),
    manifest=Path(snakemake.output.manifest),
)

raise SystemExit(main(paths=paths, log=Path(snakemake.log[0])))
