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


rule smoketest:
    default_target: True
    input:
        metrics=rules.synthetic_evaluate_model.output.metrics,
        inference=rules.synthetic_infer_model.output.inference,
        cohort=rules.synthetic_build_cohort.output.cohort,
    params:
        code=code_fingerprint("workflow/scripts/smoketest_summary.py"),
        corpus=SYNTHETIC,
        outputs=SMOKETEST,
        logs=SMOKETEST_LOGS,
    script:
        "../scripts/smoketest_summary.py"
