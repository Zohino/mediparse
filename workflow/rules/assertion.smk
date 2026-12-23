rule evaluate_assertion:
    input:
        notes="<resources>/ext-notes/notes.csv",
        labels="<resources>/ext-notes/labels.csv",
        rules="config/assertion_rules.json",
        config="config/ext_notes.json",
    output:
        mentions="<resources>/assertion/{part}.parquet",
        manifest="<results>/assertion/{part}.json",
    log:
        "<logs>/assertion/{part}.log",
    wildcard_constraints:
        part="development|test",
    params:
        code=code_fingerprint("workflow/scripts/evaluate_assertion.py"),
    script:
        "../scripts/evaluate_assertion.py"
