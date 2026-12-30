"""Krok Snakemake: samostatné měření celé cesty extrakce."""

from pathlib import Path

from mediparse.entrypoints.extraction_costs import ExtractionCostsPaths, main

paths = ExtractionCostsPaths(
    **{
        name: Path(snakemake.input[name])
        for name in (
            "cohort",
            "terms",
            "candidates",
            "lexicon",
            "categories",
            "selection",
            "assertion",
            "protocol",
            "slots_manifest",
        )
    },
    ner_config=Path(p) if (p := snakemake.input.get("ner_config")) else None,
    mentions_manifest=Path(p)
    if (p := snakemake.input.get("mentions_manifest"))
    else None,
    costs=Path(snakemake.output.costs),
)

raise SystemExit(
    main(
        paths=paths,
        method=snakemake.wildcards.method,
        device=snakemake.wildcards.device,
        threads=snakemake.threads,
        log=Path(snakemake.log[0]),
    )
)
