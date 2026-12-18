# Špička pokusu doladění × 4,5 (poměr zpráv tréninku); embeddingy a evaluace
# jsou odhady. Skutečné nároky změří benchmark každého jobu.
TRAINING_MEMORY_MB = {"classical": 96000, "embeddings": 40000, "networks": 48000}
EVALUATION_MEMORY_MB = 32000


rule make_splits:
    input:
        cohort="<resources>/cohort.parquet",
        config=SPLIT,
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
        model=directory("<resources>/model-{row}-fold-{fold}"),
        predictions="<resources>/predictions-{row}-fold-{fold}.parquet",
        manifest="<results>/experiment/{row}/fold-{fold}/run_manifest.json",
        costs="<results>/experiment/{row}/fold-{fold}/training_costs.json",
    log:
        "<logs>/experiment/{row}/fold-{fold}/train_model.log",
    benchmark:
        # repeat() by zopakovalo celý trénink, proto měříme jediný běh.
        "<results>/experiment/{row}/fold-{fold}/benchmarks/train_model.tsv"
    threads: lambda w: row_threads(RUNS[w.row])
    resources:
        gpu=lambda w: row_gpus(RUNS[w.row], TRAINING[MODE]),
        mem_mb=lambda w: TRAINING_MEMORY_MB[RUNS[w.row]],
    params:
        # Parametr řádku přeplánuje jen jeho změnu; matice jako vstup by přepočítala všechny.
        matrix=MATRIX,
        row=lambda w: row_declaration(MATRIX, w.row),
        code=code_fingerprint("workflow/scripts/train_model.py"),
    script:
        "../scripts/train_model.py"


rule evaluate_model:
    input:
        predictions=expand(
            rules.train_model.output.predictions, fold=FOLDS, allow_missing=True
        ),
        cohort="<resources>/cohort.parquet",
        split="<resources>/splits.parquet",
        training_manifests=expand(
            rules.train_model.output.manifest, fold=FOLDS, allow_missing=True
        ),
    output:
        metrics="<results>/experiment/{row}/metrics.parquet",
        manifest="<results>/experiment/{row}/evaluation_manifest.json",
    log:
        "<logs>/experiment/{row}/evaluate_model.log",
    benchmark:
        "<results>/experiment/{row}/benchmarks/evaluate_model.tsv"
    resources:
        mem_mb=EVALUATION_MEMORY_MB,
    params:
        code=code_fingerprint("workflow/scripts/evaluate_model.py"),
    script:
        "../scripts/evaluate_model.py"


rule infer_model:
    input:
        lemmas="<resources>/lemmas-en.parquet",
        cohort="<resources>/cohort.parquet",
        training_manifest="<results>/experiment/{row}/fold-{fold}/run_manifest.json",
        lexicon="config/section_headers.json",
        rule="config/decision_rule.json",
        model="<resources>/model-{row}-fold-{fold}",
        predictions="<resources>/predictions-{row}-fold-{fold}.parquet",
    output:
        inference="<resources>/inference-{row}-fold-{fold}.parquet",
        costs="<results>/experiment/{row}/fold-{fold}/inference_costs.json",
        manifest="<results>/experiment/{row}/fold-{fold}/inference_manifest.json",
    log:
        "<logs>/experiment/{row}/fold-{fold}/infer_model.log",
    benchmark:
        "<results>/experiment/{row}/fold-{fold}/benchmarks/infer_model.tsv"
    # Měření využije všechna jádra a vyloučí souběžnou inferenci.
    threads: workflow.cores
    params:
        code=code_fingerprint("workflow/scripts/infer_model.py"),
    script:
        "../scripts/infer_model.py"


rule run_table:
    input:
        metrics=expand(rules.evaluate_model.output.metrics, row=RUNS),
        evaluations=expand(rules.evaluate_model.output.manifest, row=RUNS),
    output:
        "<results>/experiment/runs.parquet",
    log:
        "<logs>/experiment/run_table.log",
    params:
        code=code_fingerprint("workflow/scripts/run_table.py"),
    script:
        "../scripts/run_table.py"


rule pareto_table:
    input:
        **stage_manifests(RUNS),
        metrics=expand(rules.evaluate_model.output.metrics, row=RUNS),
        evaluations=expand(rules.evaluate_model.output.manifest, row=RUNS),
        training_manifests=expand(
            rules.train_model.output.manifest, row=RUNS, fold=FOLDS
        ),
        training_costs=expand(rules.train_model.output.costs, row=RUNS, fold=FOLDS),
        inference_costs=expand(rules.infer_model.output.costs, row=RUNS, fold=FOLDS),
        inference_manifests=expand(
            rules.infer_model.output.manifest, row=RUNS, fold=FOLDS
        ),
        training_benchmarks=expand(rules.train_model.benchmark, row=RUNS, fold=FOLDS),
        inference_benchmarks=expand(rules.infer_model.benchmark, row=RUNS, fold=FOLDS),
        rule="config/decision_rule.json",
    output:
        "<results>/experiment/pareto.parquet",
    log:
        "<logs>/experiment/pareto_table.log",
    params:
        rows=RUNS,
        folds=FOLDS,
        code=code_fingerprint("workflow/scripts/pareto_table.py"),
    script:
        "../scripts/pareto_table.py"
