rule build_cohort:
    input:
        discharge="<resources>/parquet/discharge.parquet",
        diagnoses="<resources>/parquet/diagnoses_icd.parquet",
        discharge_source="<resources>/parquet/discharge.source.json",
        diagnoses_source="<resources>/parquet/diagnoses_icd.source.json",
        candidates="config/diagnosis_candidates.json",
        corpus_rule="config/input_corpus.json",
    output:
        cohort="<resources>/cohort.parquet",
        manifest="<results>/cohort/manifest.json",
    log:
        "<logs>/cohort/build_cohort.log",
    params:
        code=code_fingerprint("workflow/scripts/build_cohort.py"),
    script:
        "../scripts/build_cohort.py"
