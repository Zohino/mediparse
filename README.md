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
  (`entity-extraction-{method}.parquet`) a jejich součty s provenance
  (`entity_extraction/{method}.json`), kde `method` je `rules`, `stanza-i2b2`
  nebo `clinical-mobilebert`; modely navíc zapisují soukromé úseky
  `ner-mentions-{model}.parquet` a veřejné manifesty
  `entity_extraction/mentions/{model}.json` (smoketest spouští jen pravidla);
  `cohort/` obsahuje manifest kohorty a `experiment/` metriky, run manifest,
  manifest evaluace, náklady a benchmarky
- `logs/smoketest/`: log generování syntetiky a logy kroků v `cohort/`,
  `extraction_reference/`, `entity_extraction/` (`{method}.log` a modelové díly
  v `mentions/`) a `experiment/`

### Testy

```sh
podman run --rm mediparse pytest
```
