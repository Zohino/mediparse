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
        unpack(lambda w: row_stage_inputs(RUNS[w.row])),
        lemmas="<resources>/lemmas-en.parquet",
        cohort="<resources>/cohort.parquet",
        settings=TRAINING[MODE],
        candidates="config/diagnosis_candidates.json",
        lexicon="config/section_headers.json",
        split="<resources>/splits.parquet",
    output:
        model=directory("<resources>/model/{row}/fold-{fold}"),
        predictions="<resources>/predictions/{row}/fold-{fold}.parquet",
        manifest="<results>/experiment/{row}/fold-{fold}/run_manifest.json",
        costs="<results>/experiment/{row}/fold-{fold}/training_costs.json",
    log:
        "<logs>/experiment/{row}/fold-{fold}/train_model.log",
    benchmark:
        # repeat() by zopakovalo celý trénink, proto měříme jediný běh.
        "<results>/experiment/{row}/fold-{fold}/benchmarks/train_model.tsv"
    params:
        # Parametr řádku přeplánuje jen jeho změnu; matice jako vstup by přepočítala všechny.
        matrix=MATRIX,
        row=lambda w: row_declaration(MATRIX, w.row),
        code=code_fingerprint("workflow/scripts/train_model.py"),
    script:
        "../scripts/train_model.py"


rule evaluate_model:
    input:
        predictions="<resources>/predictions/{row}/fold-{fold}.parquet",
        cohort="<resources>/cohort.parquet",
        split="<resources>/splits.parquet",
        training_manifest="<results>/experiment/{row}/fold-{fold}/run_manifest.json",
    output:
        metrics="<results>/experiment/{row}/fold-{fold}/metrics.parquet",
        manifest="<results>/experiment/{row}/fold-{fold}/evaluation_manifest.json",
    log:
        "<logs>/experiment/{row}/fold-{fold}/evaluate_model.log",
    params:
        code=code_fingerprint("workflow/scripts/evaluate_model.py"),
    script:
        "../scripts/evaluate_model.py"


rule infer_model:
    input:
        lemmas="<resources>/lemmas-en.parquet",
        cohort="<resources>/cohort.parquet",
        manifest="<results>/experiment/{row}/fold-{fold}/run_manifest.json",
        lexicon="config/section_headers.json",
        model="<resources>/model/{row}/fold-{fold}",
        predictions="<resources>/predictions/{row}/fold-{fold}.parquet",
    output:
        inference="<resources>/inference/{row}/fold-{fold}.parquet",
        costs="<results>/experiment/{row}/fold-{fold}/inference_costs.json",
    log:
        "<logs>/experiment/{row}/fold-{fold}/infer_model.log",
    benchmark:
        "<results>/experiment/{row}/fold-{fold}/benchmarks/infer_model.tsv"
    params:
        code=code_fingerprint("workflow/scripts/infer_model.py"),
    script:
        "../scripts/infer_model.py"
