"""Krok Snakemake: strukturovaná reference extrakce a manifest."""

from pathlib import Path

from mediparse.entrypoints.extraction_reference import ExtractionReferencePaths, main

paths = ExtractionReferencePaths(
    cohort=Path(snakemake.input.cohort),
    discharge=Path(snakemake.input.discharge),
    diagnoses=Path(snakemake.input.diagnoses),
    procedures=Path(snakemake.input.procedures),
    prescriptions=Path(snakemake.input.prescriptions),
    candidates=Path(snakemake.input.candidates),
    terms=Path(snakemake.input.terms),
    icd=Path(snakemake.input.gems).parent,
    reference=Path(snakemake.output.reference),
    manifest=Path(snakemake.output.manifest),
)

raise SystemExit(main(paths=paths, log=Path(snakemake.log[0])))
