rule translation_corpus:
    input:
        requests="<resources>/translation/cohort/requests.jsonl",
        # Adaptér čte karanténu z adresáře; tento vstup zajistí přepočet po její změně.
        defects="<resources>/translation/cohort/quarantine/defects.json",
        source="<resources>/cohort.parquet",
        target="<resources>/cohort-cs.parquet",
    output:
        "<results>/translation/cohort.json",
    log:
        "<logs>/translation/corpus.log",
    params:
        code=code_fingerprint("workflow/scripts/translation_corpus.py"),
    script:
        "../scripts/translation_corpus.py"
