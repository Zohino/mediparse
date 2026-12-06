rule synthetic_mimic:
    input:
        plans=SYNTHETIC / "plans.jsonl",
        notes=sorted((SYNTHETIC / "en").glob("*.txt")),
        candidates="config/diagnosis_candidates.json",
    output:
        tables_marker=SMOKETEST / "parquet/synthetic.json",
        artifacts_marker=SMOKETEST / "synthetic.json",
        discharge=SMOKETEST / "parquet/discharge.parquet",
        diagnoses=SMOKETEST / "parquet/diagnoses_icd.parquet",
        discharge_source=SMOKETEST / "parquet/discharge.source.json",
        diagnoses_source=SMOKETEST / "parquet/diagnoses_icd.source.json",
    log:
        SMOKETEST_LOGS / "synthetic_mimic.log",
    params:
        code=code_fingerprint("workflow/scripts/synthetic_mimic.py"),
        corpus=SYNTHETIC,
        # Manifest vytváří validate_mimic nad daty MIMIC; jako input by byl uzlem
        # jeho DAG a přepočet by řídil mtime. Otisk obsahu přeplánuje smoketest
        # po nové validaci. Lambda odloží čtení na sestavení DAG se smoketestem;
        # otisk při parsování by po selhané validaci (Snakemake výstup předem
        # smaže) shodil každé volání snakemake.
        manifest=MIMIC_MANIFEST,
        manifest_sha256=lambda wildcards: file_fingerprint(MIMIC_MANIFEST),
    script:
        "../scripts/synthetic_mimic.py"


rule synthetic_czech_cohort:
    input:
        cohort=SMOKETEST / "cohort.parquet",
        czech=SYNTHETIC / "cs.parquet",
    output:
        SMOKETEST / "cohort-cs.parquet",
    log:
        SMOKETEST_LOGS / "synthetic_czech_cohort.log",
    params:
        code=code_fingerprint("workflow/scripts/synthetic_czech_cohort.py"),
    script:
        "../scripts/synthetic_czech_cohort.py"
