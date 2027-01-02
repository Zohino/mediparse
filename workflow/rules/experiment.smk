# Klasika: špička 34 858 MB + asi 2 GiB na strom a rezerva. Síť: špička
# doladění × 4,5 (poměr zpráv tréninku). Embeddingy a evaluace jsou odhady.
# Skutečné nároky změří benchmark každého jobu.
TRAINING_MEMORY_MB = {"classical": 48000, "embeddings": 40000, "networks": 48000}
EVALUATION_MEMORY_MB = 32000
GPU_ROWS = [
    row for row in ENGLISH_RUNS if row_device(MATRIX, row, TRAINING[MODE]) == "cuda"
]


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
        unpack(row_corpus),
        unpack(lambda w: row_stage_inputs(MATRIX, w.row)),
        settings=TRAINING[MODE],
        candidates="config/diagnosis_candidates.json",
        lexicon="config/section_headers.json",
        split="<resources>/splits.parquet",
    output:
        model=directory("<resources>/model-{row}-fold-{fold}"),
        predictions="<resources>/predictions-{row}-fold-{fold}.parquet",
        manifest=EXPERIMENT_OUTPUTS["training_manifest"],
        costs=EXPERIMENT_OUTPUTS["training_costs"],
    log:
        "<logs>/experiment/{row}/fold-{fold}/train_model.log",
    benchmark:
        # repeat() by zopakovalo celý trénink, proto měříme jediný běh.
        EXPERIMENT_OUTPUTS["training_benchmark"]
    threads: lambda w: row_threads(MATRIX, w.row)
    resources:
        gpu=lambda w: row_gpus(MATRIX, w.row, TRAINING[MODE]),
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
        unpack(row_cohort),
        predictions=expand(
            rules.train_model.output.predictions, fold=FOLDS, allow_missing=True
        ),
        split="<resources>/splits.parquet",
        training_manifests=expand(
            rules.train_model.output.manifest, fold=FOLDS, allow_missing=True
        ),
    output:
        metrics=EXPERIMENT_OUTPUTS["metrics"],
        manifest=EXPERIMENT_OUTPUTS["evaluation_manifest"],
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
        unpack(row_corpus),
        tagger=lambda w: lemmatizer_files(LANGUAGES[w.row]),
        training_manifest=EXPERIMENT_OUTPUTS["training_manifest"],
        lexicon="config/section_headers.json",
        protocol="config/measurement_protocol.json",
        model="<resources>/model-{row}-fold-{fold}",
        predictions="<resources>/predictions-{row}-fold-{fold}.parquet",
    output:
        inference="<resources>/inference-{row}-fold-{fold}.parquet",
        costs=EXPERIMENT_OUTPUTS["inference_costs"],
        manifest=EXPERIMENT_OUTPUTS["inference_manifest"],
    log:
        "<logs>/experiment/{row}/fold-{fold}/infer_model.log",
    benchmark:
        EXPERIMENT_OUTPUTS["inference_benchmark"]
    # Rezervace všech jader vyloučí souběžnou inferenci; měření omezí protokol měření.
    threads: workflow.cores
    params:
        device=lambda w: row_device(MATRIX, w.row, TRAINING[MODE]),
        code=code_fingerprint("workflow/scripts/infer_model.py"),
    script:
        "../scripts/infer_model.py"


rule score_validation:
    input:
        unpack(row_corpus),
        split="<resources>/splits.parquet",
        training_manifest=EXPERIMENT_OUTPUTS["training_manifest"],
        inference_manifest=EXPERIMENT_OUTPUTS["inference_manifest"],
        lexicon="config/section_headers.json",
        model="<resources>/model-{row}-fold-{fold}",
        predictions="<resources>/predictions-{row}-fold-{fold}.parquet",
    output:
        scores="<resources>/validation-{row}-fold-{fold}.parquet",
        manifest="<results>/experiment/{row}/fold-{fold}/validation_manifest.json",
    log:
        "<logs>/experiment/{row}/fold-{fold}/score_validation.log",
    threads: lambda w: row_threads(MATRIX, w.row)
    resources:
        gpu=lambda w: row_gpus(MATRIX, w.row, TRAINING[MODE]),
        mem_mb=EVALUATION_MEMORY_MB,
    params:
        device=lambda w: row_device(MATRIX, w.row, TRAINING[MODE]),
        code=code_fingerprint("workflow/scripts/score_validation.py"),
    script:
        "../scripts/score_validation.py"


use rule infer_model as infer_model_cpu with:
    output:
        inference="<resources>/inference-cpu-{row}-fold-{fold}.parquet",
        costs=EXPERIMENT_OUTPUTS["cpu_inference_costs"],
        manifest=EXPERIMENT_OUTPUTS["cpu_inference_manifest"],
    log:
        "<logs>/experiment/{row}/fold-{fold}/infer_model_cpu.log",
    benchmark:
        EXPERIMENT_OUTPUTS["cpu_inference_benchmark"]
    wildcard_constraints:
        row="|".join(GPU_ROWS),
    params:
        device="cpu",


rule run_table:
    input:
        metrics=expand(rules.evaluate_model.output.metrics, row=ENGLISH_RUNS),
        evaluations=expand(rules.evaluate_model.output.manifest, row=ENGLISH_RUNS),
    output:
        "<results>/experiment/runs.parquet",
    log:
        "<logs>/experiment/run_table.log",
    params:
        code=code_fingerprint("workflow/scripts/run_table.py"),
    script:
        "../scripts/run_table.py"


rule quality_table:
    input:
        predictions=expand(
            rules.train_model.output.predictions, row=COMPARED_ROWS, fold=FOLDS
        ),
        metrics=expand(rules.evaluate_model.output.metrics, row=COMPARED_ROWS),
        evaluations=expand(rules.evaluate_model.output.manifest, row=COMPARED_ROWS),
        cohort="<resources>/cohort.parquet",
        plan="config/quality_intervals.json",
    output:
        quality="<results>/experiment/quality.parquet",
        manifest="<results>/experiment/quality_manifest.json",
    log:
        "<logs>/experiment/quality_table.log",
    resources:
        mem_mb=EVALUATION_MEMORY_MB,
    params:
        folds=FOLDS,
        code=code_fingerprint("workflow/scripts/quality_table.py"),
    script:
        "../scripts/quality_table.py"


rule calibration_table:
    input:
        plan="config/calibration.json",
        predictions=expand(
            rules.train_model.output.predictions, row=COMPARED_ROWS, fold=FOLDS
        ),
        metrics=expand(rules.evaluate_model.output.metrics, row=COMPARED_ROWS),
        evaluations=expand(rules.evaluate_model.output.manifest, row=COMPARED_ROWS),
        scores=expand(
            rules.score_validation.output.scores, row=COMPARED_ROWS, fold=FOLDS
        ),
        validations=expand(
            rules.score_validation.output.manifest, row=COMPARED_ROWS, fold=FOLDS
        ),
        cohort="<resources>/cohort.parquet",
    output:
        calibration="<results>/experiment/calibration.parquet",
        bins="<results>/experiment/calibration_bins.parquet",
        manifest="<results>/experiment/calibration_manifest.json",
    log:
        "<logs>/experiment/calibration_table.log",
    resources:
        mem_mb=EVALUATION_MEMORY_MB,
    params:
        folds=FOLDS,
        code=code_fingerprint("workflow/scripts/calibration_table.py"),
    script:
        "../scripts/calibration_table.py"


rule pareto_table:
    input:
        **stage_manifests(MATRIX),
        metrics=expand(rules.evaluate_model.output.metrics, row=ENGLISH_RUNS),
        evaluations=expand(rules.evaluate_model.output.manifest, row=ENGLISH_RUNS),
        training_manifests=expand(
            rules.train_model.output.manifest, row=ENGLISH_RUNS, fold=FOLDS
        ),
        training_costs=expand(
            rules.train_model.output.costs, row=ENGLISH_RUNS, fold=FOLDS
        ),
        inference_costs=expand(
            rules.infer_model.output.costs, row=ENGLISH_RUNS, fold=FOLDS
        ),
        inference_manifests=expand(
            rules.infer_model.output.manifest, row=ENGLISH_RUNS, fold=FOLDS
        ),
        cpu_inference_costs=expand(
            EXPERIMENT_OUTPUTS["cpu_inference_costs"], row=GPU_ROWS, fold=FOLDS
        ),
        cpu_inference_manifests=expand(
            EXPERIMENT_OUTPUTS["cpu_inference_manifest"], row=GPU_ROWS, fold=FOLDS
        ),
        training_benchmarks=expand(
            rules.train_model.benchmark, row=ENGLISH_RUNS, fold=FOLDS
        ),
        inference_benchmarks=expand(
            rules.infer_model.benchmark, row=ENGLISH_RUNS, fold=FOLDS
        ),
        protocol="config/measurement_protocol.json",
        cost_model="config/cost_model.json",
    output:
        pareto="<results>/experiment/pareto.parquet",
        cost_folds="<results>/experiment/cost_folds.parquet",
        cost_comparisons="<results>/experiment/cost_comparisons.parquet",
    log:
        "<logs>/experiment/pareto_table.log",
    params:
        rows=ENGLISH_RUNS,
        refinements={
            row: row_stage_inputs(MATRIX, row)["refinement"] for row in ENGLISH_RUNS
        },
        cpu_rows=GPU_ROWS,
        folds=FOLDS,
        code=code_fingerprint("workflow/scripts/pareto_table.py"),
    script:
        "../scripts/pareto_table.py"


IMPORTANCE_ROWS = [row for row in COMPARED_ROWS if RUNS[row] == "classical"]


rule feature_importance:
    input:
        unpack(row_corpus),
        models=expand(rules.train_model.output.model, fold=FOLDS, allow_missing=True),
        predictions=expand(
            rules.train_model.output.predictions, fold=FOLDS, allow_missing=True
        ),
        training_manifests=expand(
            rules.train_model.output.manifest, fold=FOLDS, allow_missing=True
        ),
        inference_manifests=expand(
            rules.infer_model.output.manifest, fold=FOLDS, allow_missing=True
        ),
        metrics=rules.evaluate_model.output.metrics,
        evaluation=rules.evaluate_model.output.manifest,
        lexicon="config/section_headers.json",
    output:
        importance="<results>/experiment/{row}/feature_importance.parquet",
        manifest="<results>/experiment/{row}/feature_importance_manifest.json",
    log:
        "<logs>/experiment/{row}/feature_importance.log",
    resources:
        mem_mb=EVALUATION_MEMORY_MB,
    params:
        code=code_fingerprint("workflow/scripts/feature_importance.py"),
    script:
        "../scripts/feature_importance.py"


# Řádek bez obou úprav rozbor chyb nepoužívá.
ERROR_ROWS = error_analysis_rows(MATRIX)


rule error_analysis:
    input:
        predictions=expand(
            rules.train_model.output.predictions, row=ERROR_ROWS, fold=FOLDS
        ),
        metrics=expand(rules.evaluate_model.output.metrics, row=ERROR_ROWS),
        evaluations=expand(rules.evaluate_model.output.manifest, row=ERROR_ROWS),
        cohort="<resources>/cohort.parquet",
        terms="config/extraction_terms.json",
        candidates="config/diagnosis_candidates.json",
        lexicon="config/section_headers.json",
        assertion="config/assertion_rules.json",
    output:
        mentions="<results>/experiment/classification_errors.parquet",
        variants="<results>/experiment/variant_errors.parquet",
        examples="<resources>/classification-errors.parquet",
        manifest="<results>/experiment/classification_errors_manifest.json",
    log:
        "<logs>/experiment/error_analysis.log",
    resources:
        mem_mb=EVALUATION_MEMORY_MB,
    params:
        folds=FOLDS,
        code=code_fingerprint("workflow/scripts/error_analysis.py"),
    script:
        "../scripts/error_analysis.py"


use rule quality_table as normalization_quality with:
    input:
        predictions=expand(
            rules.train_model.output.predictions, row=NORMALIZATION_ROWS, fold=FOLDS
        ),
        metrics=expand(rules.evaluate_model.output.metrics, row=NORMALIZATION_ROWS),
        evaluations=expand(rules.evaluate_model.output.manifest, row=NORMALIZATION_ROWS),
        cohort="<resources>/cohort.parquet",
        plan="config/quality_intervals.json",
    output:
        quality="<results>/experiment/normalization_quality.parquet",
        manifest="<results>/experiment/normalization_quality_manifest.json",
    log:
        "<logs>/experiment/normalization_quality.log",
