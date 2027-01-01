rule extract_sex:
    input:
        cohort="<resources>/cohort.parquet",
        patients="<resources>/parquet/patients.parquet",
        patients_source="<resources>/parquet/patients.source.json",
        lexicon="config/section_headers.json",
    output:
        manifest="<results>/sex_extraction/manifest.json",
    log:
        "<logs>/sex_extraction/extract_sex.log",
    params:
        code=code_fingerprint("workflow/scripts/extract_sex.py"),
    script:
        "../scripts/extract_sex.py"


rule build_extraction_reference:
    input:
        cohort="<resources>/cohort.parquet",
        discharge="<resources>/parquet/discharge.parquet",
        diagnoses="<resources>/parquet/diagnoses_icd.parquet",
        procedures="<resources>/parquet/procedures_icd.parquet",
        prescriptions="<resources>/parquet/prescriptions.parquet",
        discharge_source="<resources>/parquet/discharge.source.json",
        diagnoses_source="<resources>/parquet/diagnoses_icd.source.json",
        procedures_source="<resources>/parquet/procedures_icd.source.json",
        prescriptions_source="<resources>/parquet/prescriptions.source.json",
        candidates="config/diagnosis_candidates.json",
        terms="config/extraction_terms.json",
        gems="resources/icd/2018_I9gem.txt",
        ccs9="resources/icd/Single_Level_CCS_2015.zip",
        ccs_diagnoses="resources/icd/ccs_dx_icd10cm_2019_1.zip",
        ccs_procedures="resources/icd/ccs_pr_icd10pcs_2020_1.zip",
    output:
        reference="<resources>/extraction-reference.parquet",
        manifest="<results>/extraction_reference/manifest.json",
    log:
        "<logs>/extraction_reference/build_extraction_reference.log",
    params:
        code=code_fingerprint("workflow/scripts/build_extraction_reference.py"),
    script:
        "../scripts/build_extraction_reference.py"


def mentions_input(wildcards) -> dict[str, str]:
    if wildcards.method == "rules":
        return {}
    return {
        "mentions": f"<resources>/ner-mentions-{wildcards.method}.parquet",
        "mentions_manifest": f"<results>/entity_extraction/mentions/{wildcards.method}.json",
    }


rule tag_mentions:
    input:
        cohort="<resources>/cohort.parquet",
        config=NER_CONFIG,
    output:
        temp("<resources>/ner-mentions-{model}-{scatteritem}.parquet"),
    log:
        "<logs>/entity_extraction/mentions/{model}-{scatteritem}.log",
    benchmark:
        "<results>/entity_extraction/mentions/benchmarks/{model}-{scatteritem}.tsv"
    resources:
        gpu=1,
    params:
        code=code_fingerprint("workflow/scripts/tag_mentions.py"),
    script:
        "../scripts/tag_mentions.py"


rule gather_mentions:
    input:
        cohort="<resources>/cohort.parquet",
        config=NER_CONFIG,
        parts=gather.mentions(
            "<resources>/ner-mentions-{{model}}-{scatteritem}.parquet"
        ),
    output:
        mentions="<resources>/ner-mentions-{model}.parquet",
        manifest="<results>/entity_extraction/mentions/{model}.json",
    log:
        "<logs>/entity_extraction/mentions/{model}.log",
    params:
        code=code_fingerprint("workflow/scripts/gather_mentions.py"),
    script:
        "../scripts/gather_mentions.py"


rule extract_entities:
    input:
        unpack(mentions_input),
        cohort="<resources>/cohort.parquet",
        terms="config/extraction_terms.json",
        candidates="config/diagnosis_candidates.json",
        lexicon="config/section_headers.json",
        categories="config/extraction_categories.json",
        selection="config/extraction_entities.json",
        assertion="config/assertion_rules.json",
    output:
        slots="<resources>/entity-extraction-{method}.parquet",
        manifest="<results>/entity_extraction/{method}.json",
    log:
        "<logs>/entity_extraction/{method}.log",
    params:
        code=code_fingerprint("workflow/scripts/extract_entities.py"),
    script:
        "../scripts/extract_entities.py"


rule measure_text_table_gap:
    input:
        slots="<resources>/entity-extraction-rules.parquet",
        reference="<resources>/extraction-reference.parquet",
        slots_manifest="<results>/entity_extraction/rules.json",
        reference_manifest="<results>/extraction_reference/manifest.json",
        lexicon="config/section_headers.json",
        categories="config/extraction_categories.json",
        selection="config/extraction_entities.json",
    output:
        manifest="<results>/text_table_gap/manifest.json",
    log:
        "<logs>/text_table_gap/measure_text_table_gap.log",
    params:
        code=code_fingerprint("workflow/scripts/measure_text_table_gap.py"),
    script:
        "../scripts/measure_text_table_gap.py"


EVALUATION_METHODS = ["rules"] + (list(NER_MODELS) if MODE == "mimic" else [])


rule evaluate_extraction:
    input:
        slots=expand(
            "<resources>/entity-extraction-{method}.parquet", method=EVALUATION_METHODS
        ),
        slots_manifests=expand(
            "<results>/entity_extraction/{method}.json", method=EVALUATION_METHODS
        ),
        reference="<resources>/extraction-reference.parquet",
        reference_manifest="<results>/extraction_reference/manifest.json",
        discharge="<resources>/parquet/discharge.parquet",
        diagnoses="<resources>/parquet/diagnoses_icd.parquet",
        lexicon="config/section_headers.json",
        categories="config/extraction_categories.json",
        selection="config/extraction_entities.json",
    output:
        summary="<results>/extraction_evaluation/summary.parquet",
        entities="<results>/extraction_evaluation/entities.parquet",
        overlaps="<results>/extraction_evaluation/overlaps.parquet",
        manifest="<results>/extraction_evaluation/manifest.json",
    log:
        "<logs>/extraction_evaluation/evaluate_extraction.log",
    params:
        methods=EVALUATION_METHODS,
        code=code_fingerprint("workflow/scripts/evaluate_extraction.py"),
    script:
        "../scripts/evaluate_extraction.py"


rule analyze_extraction_errors:
    input:
        cohort="<resources>/cohort.parquet",
        terms="config/extraction_terms.json",
        candidates="config/diagnosis_candidates.json",
        lexicon="config/section_headers.json",
        categories="config/extraction_categories.json",
        selection="config/extraction_entities.json",
        assertion="config/assertion_rules.json",
        slots=expand(
            "<resources>/entity-extraction-{method}.parquet", method=EVALUATION_METHODS
        ),
        slots_manifests=expand(
            "<results>/entity_extraction/{method}.json", method=EVALUATION_METHODS
        ),
        reference="<resources>/extraction-reference.parquet",
        reference_manifest="<results>/extraction_reference/manifest.json",
    output:
        evidence="<resources>/extraction-evidence.parquet",
        errors="<results>/extraction_errors/errors.parquet",
        expressions="<results>/extraction_errors/expressions.parquet",
        cues="<results>/extraction_errors/cues.parquet",
        manifest="<results>/extraction_errors/manifest.json",
    log:
        "<logs>/extraction_errors/analyze_extraction_errors.log",
    params:
        methods=EVALUATION_METHODS,
        code=code_fingerprint("workflow/scripts/analyze_extraction_errors.py"),
    script:
        "../scripts/analyze_extraction_errors.py"


EXTRACTION_COST_RUNS = ["rules-cpu"] + (
    [f"{model}-{device}" for model in NER_MODELS for device in ("cuda", "cpu")]
    if MODE == "mimic"
    else []
)


def extraction_cost_inputs(wildcards) -> dict[str, str]:
    if wildcards.method == "rules":
        return {}
    return {
        "ner_config": NER_CONFIG,
        "mentions_manifest": f"<results>/entity_extraction/mentions/{wildcards.method}.json",
    }


rule measure_extraction_costs:
    input:
        unpack(extraction_cost_inputs),
        cohort="<resources>/cohort.parquet",
        terms="config/extraction_terms.json",
        candidates="config/diagnosis_candidates.json",
        lexicon="config/section_headers.json",
        categories="config/extraction_categories.json",
        selection="config/extraction_entities.json",
        assertion="config/assertion_rules.json",
        protocol="config/measurement_protocol.json",
        slots_manifest="<results>/entity_extraction/{method}.json",
    output:
        costs="<results>/extraction_costs/{method}-{device}.json",
    log:
        "<logs>/extraction_costs/{method}-{device}.log",
    # Rezervace všech jader vyloučí souběh měření i jiných kroků pipeline.
    threads: workflow.cores
    params:
        code=code_fingerprint("workflow/scripts/measure_extraction_costs.py"),
    script:
        "../scripts/measure_extraction_costs.py"


rule extraction_costs_table:
    input:
        costs=expand("<results>/extraction_costs/{run}.json", run=EXTRACTION_COST_RUNS),
        cost_model="config/cost_model.json",
    output:
        costs="<results>/extraction_costs/costs.parquet",
    log:
        "<logs>/extraction_costs/extraction_costs_table.log",
    params:
        code=code_fingerprint("workflow/scripts/extraction_costs_table.py"),
    script:
        "../scripts/extraction_costs_table.py"


rule count_unlinked_expressions:
    input:
        cohort="<resources>/cohort.parquet",
        mentions="<resources>/ner-mentions-{model}.parquet",
        mentions_manifest="<results>/entity_extraction/mentions/{model}.json",
        slots_manifest="<results>/entity_extraction/{model}.json",
        terms="config/extraction_terms.json",
        candidates="config/diagnosis_candidates.json",
    output:
        all_expressions="<resources>/unlinked-expressions-{model}.parquet",
        expressions="<results>/unlinked_expressions/{model}.parquet",
        manifest="<results>/unlinked_expressions/{model}.json",
    log:
        "<logs>/unlinked_expressions/{model}.log",
    params:
        code=code_fingerprint("workflow/scripts/count_unlinked_expressions.py"),
    script:
        "../scripts/count_unlinked_expressions.py"
