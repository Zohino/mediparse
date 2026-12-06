rule make_splits:
    input:
        cohort="<resources>/cohort.parquet",
        config="config/split.json",
    output:
        "<resources>/splits.parquet",
    log:
        "<logs>/experiment/make_splits.log",
    params:
        code=code_fingerprint("workflow/scripts/make_splits.py"),
    script:
        "../scripts/make_splits.py"


rule train_model:
    input:
        lemmas="<resources>/lemmas-en.parquet",
        cohort="<resources>/cohort.parquet",
        config="config/training.json",
        stage="config/stage_classical.json",
        candidates="config/diagnosis_candidates.json",
        lexicon="config/section_headers.json",
        split="<resources>/splits.parquet",
    output:
        model=directory("<resources>/model"),
        predictions="<resources>/predictions.parquet",
        manifest="<results>/experiment/run_manifest.json",
        costs="<results>/experiment/training_costs.json",
    log:
        "<logs>/experiment/train_model.log",
    benchmark:
        # repeat() by zopakovalo celý trénink, proto měříme jediný běh.
        "<results>/experiment/benchmarks/train_model.tsv"
    params:
        code=code_fingerprint("workflow/scripts/train_model.py"),
    script:
        "../scripts/train_model.py"


rule evaluate_model:
    input:
        predictions="<resources>/predictions.parquet",
        cohort="<resources>/cohort.parquet",
        split="<resources>/splits.parquet",
        training_manifest="<results>/experiment/run_manifest.json",
    output:
        metrics="<results>/experiment/metrics.parquet",
        manifest="<results>/experiment/evaluation_manifest.json",
    log:
        "<logs>/experiment/evaluate_model.log",
    params:
        code=code_fingerprint("workflow/scripts/evaluate_model.py"),
    script:
        "../scripts/evaluate_model.py"


rule infer_model:
    input:
        lemmas="<resources>/lemmas-en.parquet",
        cohort="<resources>/cohort.parquet",
        config="config/training.json",
        lexicon="config/section_headers.json",
        model="<resources>/model",
        predictions="<resources>/predictions.parquet",
    output:
        inference="<resources>/inference.parquet",
        costs="<results>/experiment/inference_costs.json",
    log:
        "<logs>/experiment/infer_model.log",
    benchmark:
        "<results>/experiment/benchmarks/infer_model.tsv"
    params:
        code=code_fingerprint("workflow/scripts/infer_model.py"),
    script:
        "../scripts/infer_model.py"
