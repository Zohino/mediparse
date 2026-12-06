"""Krok Snakemake: česká varianta vybrané kohorty smoketestu."""

from pathlib import Path

from mediparse.synthetic.entrypoints.czech_cohort import CzechCohortPaths, main

paths = CzechCohortPaths(
    cohort=Path(snakemake.input.cohort),
    czech=Path(snakemake.input.czech),
    output=Path(snakemake.output[0]),
)
raise SystemExit(main(paths=paths, log=Path(snakemake.log[0])))
