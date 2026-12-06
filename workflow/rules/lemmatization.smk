rule lemmatize_shard:
    input:
        cohort=lambda wildcards: COHORTS[wildcards.language],
        model=lambda wildcards: lemmatizer_files(wildcards.language),
    output:
        temp("<resources>/lemmas-{language}-{scatteritem}.parquet"),
    log:
        "<logs>/lemmatization/{language}-{scatteritem}.log",
    benchmark:
        "<results>/lemmatization/benchmarks/{language}-{scatteritem}.tsv"
    params:
        code=code_fingerprint("workflow/scripts/lemmatize_shard.py"),
    script:
        "../scripts/lemmatize_shard.py"


rule gather_lemmas:
    input:
        cohort=lambda wildcards: COHORTS[wildcards.language],
        model=lambda wildcards: lemmatizer_files(wildcards.language),
        parts=gather.lemmas("<resources>/lemmas-{{language}}-{scatteritem}.parquet"),
    output:
        lemmas="<resources>/lemmas-{language}.parquet",
        manifest="<results>/lemmatization/{language}.json",
    log:
        "<logs>/lemmatization/{language}.log",
    params:
        code=code_fingerprint("workflow/scripts/gather_lemmas.py"),
    script:
        "../scripts/gather_lemmas.py"
