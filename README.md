# Automatická extrakce informací z lékařských zpráv pomocí NLP

Repozitář k bakalářské práci zaměřené na NLP v lékařských zprávách. Obsahuje
experimenty s klasifikací nálezů (pozitivní/negativní), NER (věk, pohlaví, komorbidity)
a porovnání klasických ML metod a transformerových modelů na veřejných datových sadách.

## Smoketest

Smoketest projde celou cestu od přípravy dat přes trénink po evaluaci na
syntetických zprávách. Běží v kontejneru bez sítě, nepotřebuje MIMIC ani
žádné credentials a trvá několik sekund po sestavení image.

Pipeline má výchozí režim `synthetic`; reálná data se volí pomocí
`--config mode=mimic` za cíli příkazu Snakemake.

### Požadavky

- git a repozitář naklonovaný přes `git clone` (archiv ZIP nestačí, run
  manifest potřebuje commit)
- podman nebo docker (použije se podman, jinak docker; přebít jde proměnnou
  `CONTAINER_ENGINE`)

### Spuštění

Linux, macOS, WSL a Git Bash (sh, bash, zsh):

```sh
./smoketest.sh
```

Windows, PowerShell i cmd:

```sh
powershell -NoProfile -ExecutionPolicy Bypass -File smoketest.ps1
```

Skript sestaví image, předá mu commit a příznak rozpracovaného stromu, v
kontejneru bez sítě pustí přípravu dat, trénink, evaluaci a načtení uloženého
modelu a na konci vypíše tabulku metrik a ukázku predikce.

### Výstupy

- `build/smoketest/`: syntetické tabulky v `parquet/`, kohorta, split, model,
  predikce a predikce uloženého modelu (`inference.parquet`), referenční tabulka
  extrakce (`extraction-reference.parquet`) a její manifest
  (`extraction_reference/manifest.json`), entity z textu
  (`entity-extraction-rules.parquet`) a jejich součty s provenance
  (`entity_extraction/rules.json`), souhrn shody pohlaví s tabulkou pacientů
  (`sex_extraction/manifest.json`), nesoulad textu a tabulky v obou směrech
  (`text_table_gap/manifest.json`) a metriky s průniky cest
  (`extraction_evaluation/{summary,entities,overlaps}.parquet`, `manifest.json`),
  doklady všech zmínek (`extraction-evidence.parquet`) a rozbor chyb po vrstvách
  (`extraction_errors/{errors,expressions,cues}.parquet`, `manifest.json`);
  `cohort/` obsahuje manifest kohorty a `experiment/` metriky, run manifest,
  manifest evaluace, náklady a benchmarky
- `logs/smoketest/`: log generování syntetiky a logy kroků v `cohort/`,
  `extraction_reference/`, `entity_extraction/` (`rules.log`),
  `sex_extraction/` (`extract_sex.log`), `text_table_gap/`
  (`measure_text_table_gap.log`), `extraction_evaluation/`
  (`evaluate_extraction.log`), `extraction_errors/`
  (`analyze_extraction_errors.log`) a `experiment/`

Nad MIMIC lze vedle pravidel spustit modely `stanza-i2b2` a `clinical-mobilebert`.
Soukromé nálezy `resources/mimic/ner-mentions-{model}.parquet` a entity
`resources/mimic/entity-extraction-{model}.parquet` doprovázejí veřejné manifesty
`results/entity_extraction/mentions/{model}.json` a
`results/entity_extraction/{model}.json`. Postup a význam součtů `links` popisuje
[průvodce daty MIMIC](docs/mimic-data.md).

Čtyři tabulky evaluace extrakce pro LaTeX se sidecary provenance vytvoří
`pixi run --frozen analysis-extraction`; výchozí vstup je
`build/smoketest/extraction_evaluation/`, výstup `build/smoketest/analysis/`.
Nad MIMIC vznikají veřejné metriky v `results/extraction_evaluation/` a log
v `logs/extraction_evaluation/evaluate_extraction.log`.

Čtyři tabulky rozboru chyb extrakce vysází
`pixi run --frozen analysis-extraction-errors` z `build/smoketest/extraction_errors/`
do `build/smoketest/analysis/`. Nad MIMIC jsou veřejné součty v
`results/extraction_errors/`, soukromé doklady bez textu zpráv v
`resources/mimic/extraction-evidence.parquet`. Tabulky
`extraction-{false-negatives,false-positives,error-expressions,error-cues}.tex`
doprovází sidecary provenance. Reálný běh a význam příčin popisuje
[průvodce daty MIMIC](docs/mimic-data.md).

Tabulku nákladů celých cest vysází `pixi run --frozen analysis-extraction-costs`
z `build/smoketest/extraction_costs/` do `build/smoketest/analysis/`.
Nad MIMIC se měří pravidla na CPU a oba modely na GPU i CPU; veřejné
JSON a `costs.parquet` jsou v `results/extraction_costs/`, tabulka
`extraction-costs.tex` se sidecarem v `results/analysis/`.
Podmínky samostatného měření a uživatelský příkaz uvádí
[průvodce daty MIMIC](docs/mimic-data.md).

Výrazy označené modely bez překryvu se slovníkem spočítá krok
`count_unlinked_expressions`. Úplné četnosti jsou soukromé v `resources/mimic/`,
veřejné výrazy s aspoň 10 zprávami a 1 % kohorty v `results/unlinked_expressions/`.
`pixi run --frozen analysis-unlinked-expressions` z nich vysází dvě tabulky
se sidecary do `results/analysis/`. Výraz mimo slovník sám o sobě neznamená chybu;
postup reálného běhu uvádí [průvodce daty MIMIC](docs/mimic-data.md).

### Testy

```sh
podman run --rm mediparse pytest
```
