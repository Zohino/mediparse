# Data MIMIC

Reálná data práce pocházejí ze čtyř projektů PhysioNetu: z MIMIC-IV-Note 2.2,
který obsahuje text zpráv, z modulu `hosp` MIMIC-IV 3.1,
z MIMIC-IV-Ext-BHC 1.2.0 a z MIMIC-III-Ext-Notes 1.0.0.
Z modulu `hosp` pocházejí diagnózy, procedury a kontext hospitalizace.
MIMIC-IV-Ext-BHC obsahuje sekci Brief Hospital Course propouštěcích zpráv, kterou
jeho autoři vytáhli vlastním regexem; práce ji používá jen jako referenci
pro validaci parseru sekcí. MIMIC-III-Ext-Notes poskytuje anotované zmínky pro měření negace.
Všechny čtyři projekty jsou pod DUA a každý má vlastní
podpis smlouvy na PhysioNetu. Do repa proto smí jen agregáty a veřejné schéma,
nikdy hodnoty z řádků. Seznam tabulek, URL a SHA-256 drží
`config/mimic_tables.json`; externí sada má vlastní `config/ext_notes.json`
a její soubory se stahují společným pravidlem až jako vstupy měření asertace.

## Postup

Výchozí režim pipeline je `synthetic`; MIMIC se spouští výslovně přes `--config mode=mimic`.

1. **Stažení.** `snakemake download_mimic --config mode=mimic` stáhne tabulky do `resources/mimic/`
   a každý soubor ověří proti otisku z oficiálních `SHA256SUMS.txt`.
2. **Kontrola otisků.** `pixi run verify-mimic` otisky přepočítá i později, například
   po přesunu dat nebo na jiném stroji. Kontrola je potřebná i po přesunu se
   zachovaným mtime, kdy Snakemake nemusí inventář znovu spustit.
   Pod neprázdnou blokující proměnnou z `data_access.json` odmítne běh před čtením souborů.
3. **Validace.** `snakemake validate_mimic --config mode=mimic` přepočte SHA-256 každého CSV a porovná
   ho s configem, i když soubor pipeline nestahovala. Ověřený otisk zapíše
   do inventáře tabulky jako `sha256` a společně s počty a sloupci do
   [`results/mimic/manifest.json`](../results/mimic/manifest.json) a flag
   `resources/mimic/validated.flag` označí úspěšnou validaci. Převod má flag na
   vstupu a bez prošlé validace nepoběží.
4. **Převod na parquet.** `snakemake parquet_mimic --config mode=mimic` převede každou validovanou
   tabulku na `resources/mimic/parquet/<tabulka>.parquet`. Vedle ní zapíše
   `<tabulka>.source.json`: `source` je jméno CSV, `source_sha256` jeho ověřený
   otisk z inventáře a `sha256` otisk zapsaného parquetu. Oba soubory jsou
   výstupem pravidla převodu.
5. **Kohorta a EDA.** Před použitím tabulky znovu spočítají otisk parquetu a
   porovnají ho s vazbou. Chybějící nebo neodpovídající vazba krok odmítne
   s pokynem převést tabulku znovu. Manifest kohorty uvádí pod jmény
   `discharge` a `diagnoses_icd` celé vazby skutečně čtených tabulek.
   Jeho příznak `dirty` označuje necommitnuté změny, i netrackované, v cestách
   s kódem (`SOURCE_PATHS` v
   [`infrastructure/source_revision.py`](../src/mediparse/infrastructure/source_revision.py));
   výstupy v `results/` a `eda/_freeze/` se nepočítají.
   Provenance EDA ověří všechny `*.parquet` v adresáři a uvede pro každou
   tabulku `csv_sha256 <tabulka>` a `parquet_sha256 <tabulka>`.

6. **Reference extrakce.** `pixi run --frozen snakemake --cores 4 build_extraction_reference --config mode=mimic`
   přiřadí všem zprávám kohorty entity z `diagnoses_icd`, `procedures_icd`
   a `prescriptions`; hospitalizaci dohledá v `discharge`. Chybějící zprávu
   nebo NULL `hadm_id` odmítne před zápisem. Zahrnuje všech 436 kandidátů
   z `config/extraction_terms.json` a poolu `config/diagnosis_candidates.json`;
   výběr entit se uplatní až při hodnocení. Výstup
   `resources/mimic/extraction-reference.parquet` obsahuje jedinečné, seřazené
   trojice `note_id`, `entity_class`, `entity`. Chybějící trojice znamená,
   že zpráva entitu podle strukturovaných tabulek nemá. Manifest
   `results/extraction_reference/manifest.json` nese přesné počty včetně nul,
   otisky kohorty, configů, veřejných map ICD, výstupu a vazby čtyř tabulek.
   Definici entit ověřují Python a R společnou fixture všech kódů.
   Předpis převádí na účinnou látku bez síly, lékové formy a soli přes názvy
   předpisů i generické a obchodní názvy z `config/extraction_terms.json`.
   Totéž pravidlo používají sešity 17 a 18 přes převod názvů připravený
   nástrojem `mediparse-eda-drug-names`.
   Uživatel spustí krok nad MIMIC a commitne veřejný manifest; test jej
   porovná s agregáty sešitů 8 a 17. Při prvním přidání manifestu je třeba
   doplnit jeho cestu do `.dockerignore`, `COPY` v `Containerfile` a `also_copy`
   v `pyproject.toml`, aby toto srovnání běželo i v kontejneru.

7. **Měření asertace.** Po podpisu vlastní smlouvy MIMIC-III-Ext-Notes spusť
   nejdřív ladicí část:

   ```bash
   pixi run --frozen snakemake --cores 1 results/assertion/development.json --config mode=mimic
   ```

   Krok stáhne `notes.csv` a `labels.csv` do `resources/mimic/ext-notes/`, ověří
   otisky a anotované pozice a rozdělí pacienty na ladicí a měřicí část.
   Tatáž místa hodnotí pravidly bez omezení dosahu (`baseline`) i s laděným
   dosahem (`tuned`). Veřejný JSON obsahuje pro obě verze matice značek a stavů
   (`counts`) a metriky negace (`metrics`), plán bootstrapu (`bootstrap`),
   percentilové intervaly F1 obou verzí i rozdílu laděná − výchozí
   (`f1_intervals`) a provenanci. Nejisté značky se do metrik ani bootstrapu
   nezahrnují. Párový bootstrap losuje celé pacienty 2 000×, s 95% intervalem
   a seedem 0 podle `config/ext_notes.json`.
   Soukromá tabulka `resources/mimic/assertion/development.parquet` obsahuje
   pozice a značky bez textů, výchozí stav ve sloupci `baseline_status`
   a laděný stav ve sloupci `status`.

   **Před spuštěním měřicí části ověř ladicí agregát:** `baseline` má
   `yes`/`negated` 66, `no`/`negated` 55 a F1 0,608 (shoda s dfbd8c7);
   `tuned` má TP 65, FP 30, FN 31 a F1 0,681. Při neshodě měřicí část
   nespouštěj a nejdřív najdi chybu. Teprve po shodě spusť **jednou**:

   ```bash
   pixi run --frozen snakemake --cores 1 results/assertion/test.json --config mode=mimic
   ```

   Pravidla jsou uzavřená a podle části `test` se už nemění.
   Výsledek na MIMIC-III-Ext-Notes je pouze odhadem pro MIMIC-IV,
   kde anotace asertace chybí a správnost nelze změřit.

Rozbor chyb na ladicí části provádí jen uživatel mimo agenty. Následující dotaz
ukazuje chyby laděné verze spolu s výchozím stavem a vypisuje text
zpráv; jeho výstup nesmí do chatu ani do repa:

```bash
pixi run --frozen python -c "
import duckdb
duckdb.sql('''SELECT m.label, m.baseline_status, m.status, substr(n.text, greatest(1, m.start - 100), 220) AS okoli
FROM 'resources/mimic/assertion/development.parquet' m
JOIN read_csv('resources/mimic/ext-notes/notes.csv') n USING (row_id)
WHERE m.label <> 'unsure' AND (m.label = 'yes') <> (m.status = 'negated')
ORDER BY m.label, m.status''').show(max_rows=500, max_width=260)"
```

8. **Extrakce entit pravidly.** Nad anglickou kohortou spusť:

   ```bash
   pixi run --frozen snakemake --cores 1 results/entity_extraction/rules.json --config mode=mimic
   ```

   Soukromá tabulka `resources/mimic/entity-extraction-rules.parquet` obsahuje
   entity po zprávách a kategoriích. Sloupec `status` rozlišuje tvrzené
   (`affirmed`) a nejisté (`uncertain`) entity; ostatní stavy se nezapisují.
   Sloupec `selected` označuje výběr z configu, nevybrané entity v tabulce
   zůstávají. V kategoriích bez reference je `selected` vždy pravda.
   Zpráva bez entity nemá řádek. Veřejný `results/entity_extraction/rules.json`
   nese počty zpráv a entit včetně nul, otisky vstupů a tabulky a prostředí běhu.

9. **Extrakce předtrénovanými modely NER.** Nad stejnou anglickou kohortou spusť
   v prostředí GPU:

   ```bash
   pixi run --frozen -e gpu snakemake --cores 2 --resources gpu=2 --rerun-incomplete --config mode=mimic --allowed-rules tag_mentions gather_mentions extract_entities -- results/entity_extraction/clinical-mobilebert.json results/entity_extraction/stanza-i2b2.json
   ```

   Modely a jejich pevné revize určuje `config/ner_models.json`. Stanza i2b2
   a ClinicalMobileBERT používají týž klinický dělič vět Stanzy. Krok
   `tag_mentions` zpracuje každý model ve 20 souvislých dílech, po dávkách
   20 zpráv; dva díly sdílejí jednu kartu. Po přerušení se dopočítají jen
   chybějící díly. Veřejné benchmarky dílů jsou v
   `results/entity_extraction/mentions/benchmarks/{model}-{scatteritem}.tsv`.
   Časy v nich vznikají při souběhu dílů na jedné kartě; při převzetí výsledků
   zahrň i tyto soubory. `gather_mentions` složí soukromé tabulky
   `resources/mimic/ner-mentions-{model}.parquet` s pozicemi a typy úseků,
   včetně řádku pro zprávu bez nálezu. Veřejné manifesty
   `results/entity_extraction/mentions/{model}.json` nesou počty nálezů podle
   typu, otisky kohorty, configu a nálezů, revize modelů a prostředí běhu.

   Společný `extract_entities` ověří otisky kohorty i nálezů a najde výrazy
   slovníku v celém textu. Stav určí nad všemi výrazy slovníku a teprve poté
   ponechá ty, které se s úsekem modelu překrývají alespoň jedním znakem.
   Celé úseky modelu do určení stavu nevstupují. Tabulky
   `resources/mimic/entity-extraction-{model}.parquet` mají stejný formát jako
   pravidla. Jejich veřejné manifesty `results/entity_extraction/{model}.json`
   navíc nesou `mentions_sha256` a `links`: za každý typ počty úseků modelu,
   které měly alespoň jeden výraz slovníku (`linked`), a úseků bez něj
   (`unlinked`). Počítají se úseky před filtrováním podle stavu, nikoli entity.
   Úseky mimo slovník zůstávají v soukromé tabulce nálezů modelu
   `resources/mimic/ner-mentions-{model}.parquet`; do tabulky entit se nepřenášejí.

   Nálezy převedené modelem jsou podmnožinou nálezů pravidel. Jejich nižší
   počet není důkazem horšího modelu; pohled popisuje průnik se slovníkem.
   Změna slovníku nebo pravidel stavu nevyžaduje novou inferenci modelů.
   Modely byly předtrénované na MIMIC-III; možné překrytí s hodnocenými texty
   je ohrožením validity. Do kontejneru se jejich váhy nepřibalují a smoketest
   spouští pouze pravidla. Reálný běh spouští výhradně uživatel mimo agenty.

10. **Extrakce pohlaví z preambule.** Po doběhnutí ostatních běhů ve stejném checkoutu spusť:

   ```bash
   pixi run --frozen snakemake --cores 1 --config mode=mimic --allowed-rules extract_sex -- results/sex_extraction/manifest.json
   ```

   Pravidlo přijímá pouze přesné F/M z prvního pole `Sex` před první
   rozpoznanou sekcí anglické zprávy. Veřejný
   `results/sex_extraction/manifest.json` nese otisky kohorty a lexikonu,
   provenance tabulky `patients`, prostředí a souhrn `agreement`.
   `counts` je tabulka četností: řádky `female` a `male` podle `patients.gender`,
   sloupce `female`, `male` a `missing` podle nálezu v textu. Počítá se po
   zprávách. `accuracy` je počet shod dělený všemi zprávami včetně nenalezených;
   `majority_share` je podíl většinového pohlaví reference po zprávách,
   tedy přesnost konstantní odpovědi. Chybějící pacient, neplatná reference
   nebo opakovaný pacient krok zastaví. Neshoda může být rozporem textu
   a tabulky; souhrn její příčinu nerozliší.

11. **Nesoulad textu a tabulky.** Nad hotovou extrakcí a referencí spusť:

   ```bash
   pixi run --frozen snakemake --cores 1 --config mode=mimic --allowed-rules measure_text_table_gap -- results/text_table_gap/manifest.json
   ```

   Veřejný `results/text_table_gap/manifest.json` počítá dvojice zpráva–entita
   a uvádí oba směry zvlášť: `text_only_share` je počet dvojic pouze v textu
   dělený všemi dvojicemi z textu, `table_only_share` je počet dvojic pouze
   v tabulce dělený všemi dvojicemi z tabulky. Při nulovém jmenovateli je podíl
   `null`. Text zahrnuje tvrzené i nejisté zmínky; počty jednotlivých entit
   zachovávají rozdělení podle stavu.

   Hlavní souhrn `candidates` zahrnuje všech 436 kandidátů, vedle stojí
   `selected` pro vybrané entity. Domácí medikace a alergie nemají vlastní
   referenční tabulku, proto v obou rozsazích berou celý slovník léků.
   Jejich `table` a `table_only_share` jsou `null`; porovnání s předpisy ve
   směru jen v textu popisuje zdroje, nikoli úspěšnost extrakce.
   `whole_note` deduplikuje entity přes kategorie celé zprávy: nový údaj nese
   jen u léků, u ostatních tříd se rovná jejich jediné kategorii.

   „Text“ je to, co našel slovník a pravidla stavu. Nesoulad zahrnuje odlišnosti
   zdrojů i přehlédnutí a omyly pravidel; bez anotací je nelze oddělit.
   Krok nečte texty ani neopakuje extrakci. Před čtením tabulek odmítne
   nesoulad otisků tabulek, kohorty nebo společných configů.

12. **Evaluace cest extrakce.** Jednotkou je dvojice zpráva–entita.
   Reálný běh spouští jen uživatel mimo prostředí agentů.
   Po přípravě reference a všech tří cest extrakce spusť:

   ```bash
   systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 /usr/bin/time -v -o /tmp/s78-eval.time \
     pixi run --frozen snakemake --cores 1 --config mode=mimic --allowed-rules evaluate_extraction -- results/extraction_evaluation/manifest.json
   pixi run --frozen analysis-extraction results/extraction_evaluation results/analysis
   ```

   Výpočet má skončit `1 of 1 steps (100%) done`.
   `--allowed-rules` ponechá hotové vstupy bez přepočtu. Evaluace modely znovu
   nespouští; ověří otisky, společný původ, součty proti manifestům a to,
   že nálezy každé cesty jsou podmnožinou nálezů pravidel.

   Veřejné soubory v `results/extraction_evaluation/`:

   - `summary.parquet`: `method`, `statuses`, `era`, `scope`, `category`;
     `text` je počet nálezů, `reference` počet kódovaných nebo předepsaných
     entit a `both` průnik. `precision = both / text`, `recall = both / reference`,
     `f1 = 2 * both / (text + reference)`; nulový jmenovatel znamená NULL.
   - `entities.parquet`: stejné počty a metriky po entitách; `entity_class`
     a `entity` určují entitu, `selected` výběr D30 a `classified` pětici
     diagnóz klasifikace.
   - `overlaps.parquet`: `scope`, `category`, `methods`, `coded`, `pairs`.
     `methods` spojuje názvy cest znakem `+`, prázdný řetězec znamená
     jen referenci. `coded` je NULL u domácí medikace a alergií, které nemají
     referenci. Průniky zahrnují jen neprázdné skupiny.
   - `manifest.json`: otisky tří výstupů, všech cest extrakce, reference,
     kohorty, tabulek období a configů, počet zpráv a prostředí.

   Hlavní řez je `scope = selected`, `statuses = counted` (tvrzené i nejisté),
   `era = NULL` (celá kohorta). Vedle stojí `candidates`, jen tvrzené
   (`affirmed`) a období `icd9` a `icd10` podle diagnostických kódů hospitalizace.
   Smíšená nebo chybějící verze vstupuje jen do celku. Souhrny kategorií sčítají
   dvojice. Reference zahrnuje i entity, které žádná cesta v textu nenašla.
   Domácí medikace a alergie vstupují pouze do průniků a vždy berou celý slovník.

   R vytvoří `extraction-agreement.tex`, `extraction-diagnoses.tex`,
   `extraction-overlaps.tex` a `extraction-sensitivity.tex` v `results/analysis/`,
   každý se sidecarem `.meta.json`. Metriky přebírá z Pythonu.
   Kontrola proti S80: pro pravidla a `counted` musí přesnost odpovídat
   `1 - text_only_share` a úplnost `1 - table_only_share` ve všech ověřovaných
   kategoriích a obou rozsazích. Součet skupin s nálezem v průnicích musí
   odpovídat počtu nálezů pravidel.

   Cesty se neřadí: modely vybírají z nálezů slovníku, proto úplnost pravidel
   nemůže být nižší. Přesnost znamená shodu s kódy a předpisy, nikoli správnost
   nálezu; zejména u zřídka kódovaných symptomů je zavádějící. Slovník i výběr
   entit vycházejí z téže kohorty a pětice diagnóz se vyhodnocuje na celé kohortě,
   takže tabulka není přímým srovnáním s klasifikací.

13. **Náklady cest extrakce.** Měří se celá cesta od textu po hotové entity:
   hledání ve slovníku, stav zmínky, u modelů i dělení vět, označení a převod
   na výrazy slovníku. Všech pět běhů používá týchž 1 000 náhodných zpráv
   anglické kohorty (seed 0, bez opakování; u menší kohorty všechny zprávy).
   Reálný běh spouští jen uživatel mimo prostředí agentů z větve s čistým
   pracovním stromem a hotovými manifesty extrakce i nálezů obou modelů.
   Notebook musí být v zásuvce, bez jiných běžících výpočtů; váhy modelů
   musí být předem v místní mezipaměti. Z hlavního checkoutu na větvi spusť:

   ```bash
   HF_HUB_OFFLINE=1 systemd-run --user --scope -p MemoryMax=18G -p MemorySwapMax=0 /usr/bin/time -v -o /tmp/s78b.time \
     pixi run --frozen -e gpu snakemake --cores all --resources gpu=1 --config mode=mimic \
     --allowed-rules measure_extraction_costs extraction_costs_table -- results/extraction_costs/costs.parquet
   pixi run --frozen analysis-extraction-costs results/extraction_costs results/analysis
   ```

   Očekávaný konec výpočtu je `6 of 6 steps (100%) done`. `--allowed-rules`
   brání přepočtu dřívější extrakce kvůli přesunutému kódu. Měření rezervuje
   všechna jádra, takže se jednotlivé cesty v pipeline nepřekrývají; samotný
   výpočet používá nejvýš 6 vláken podle protokolu. Pravidla běží na CPU,
   Stanza a ClinicalMobileBERT postupně na GPU i CPU, s dávkami 20 zpráv.
   Stanza používá 128 vět na obou zařízeních v dávkovém okně i při měření
   jedné zprávy. Transformer na GPU používá 128 vět v dávkovém okně
   a 32 vět pro jednu zprávu (studený start, zahřátí a latence); na CPU
   používá vždy 32 vět. Menší dávka pro jednu zprávu omezuje výplň na
   nejdelší větu, zatímco řazení vět přes více zpráv umožňuje efektivnější
   dávku 128. Označování celé kohorty nadále používá 32 vět u Stanzy
   kvůli souběhu dvou procesů a 128 u transformeru i pro jednu zprávu.

   Po studeném startu (načtení a první zpráva) následuje zahřátí, dávkové
   okno a latence po jedné zprávě. Základní importy knihoven proběhnou
   před měřením; moduly konkrétní architektury může knihovna ještě líně
   importovat při načítání vah. Dávka se opakuje, dokud
   netrvá alespoň 60 s; propustnost i energie zahrnují všechny průchody.
   Veřejné `results/extraction_costs/{rules-cpu,stanza-i2b2-cuda,stanza-i2b2-cpu,clinical-mobilebert-cuda,clinical-mobilebert-cpu}.json`
   obsahují parametry, časy, energii, hardware, prostředí a otisky kohorty,
   šesti configů, protokolu a manifestů extrakce i modelových nálezů.
   `sentence_batch` udává dávku vět v dávkovém okně,
   `single_note_sentence_batch` při jedné zprávě; u pravidel jsou obě
   hodnoty `null`.
   Před měřením se původ ověřuje proti zveřejněné extrakci. Tabulka
   `results/extraction_costs/costs.parquet` odmítá různé kohorty, configy,
   protokoly, plány, délky okna, vlákna, stroje a revize zdrojů.
   Zkontroluj referenční stroj, `batch.seconds >= 60`, vyplněnou energii
   a `environment.source.dirty = false` ve všech pěti JSON.

   R vytvoří `results/analysis/extraction-costs.tex` se sidecarem `.meta.json`
   a před sazbou ověří otisky JSON. Sloupce uvádějí cestu, zařízení,
   medián a p95 latence v ms, propustnost ve zprávách/s, energii v J/zprávu
   a cenu v Kč za milion zpráv. Energie je součet RAPL a NVML včetně klidu
   celého zařízení a nevyužité karty; bez některého čítače je energie
   i cena nezměřená (`NULL`, v tabulce „–“). Cena používá základní cenu
   elektřiny z `config/cost_model.json`, nezahrnuje pořízení ani obsluhu stroje.
   Pomalejší cesta nese více klidového odběru. Opakované dávkové okno se jednou
   lišilo až o 34 % bez známé příčiny, proto se rozdíly mezi modely menší
   než asi třetina nevykládají. S klasifikací jde jen
   o orientační srovnání: ta měřila celé foldy, extrakce vzorek kohorty.
   Smoketest měří pouze pravidla na CPU a prodlouží se asi o minutu a půl.

14. **Výrazy modelů mimo slovník.** Krok používá hotové nálezy obou modelů
   a stejné propojení jako extrakce: mimo slovník je úsek bez překryvu
   s výrazem slovníku na daném místě textu. Modely znovu nespouští.
   Reálný běh spouští jen uživatel z hlavního checkoutu s čistým pracovním stromem:

   ```bash
   pixi run --frozen snakemake -n --config mode=mimic --allowed-rules count_unlinked_expressions -- results/unlinked_expressions/stanza-i2b2.json results/unlinked_expressions/clinical-mobilebert.json
   ```

   Očekávají se pouze dva joby `count_unlinked_expressions`. Reálný běh:

   ```bash
   systemd-run --user --scope -p MemoryMax=18G -p MemorySwapMax=0 /usr/bin/time -v -o /tmp/unlinked-expressions.time \
     pixi run --frozen snakemake --cores 1 --config mode=mimic --allowed-rules count_unlinked_expressions -- \
     results/unlinked_expressions/stanza-i2b2.json results/unlinked_expressions/clinical-mobilebert.json &&
     pixi run --frozen analysis-unlinked-expressions
   ```

   Očekávaný konec výpočtu je `2 of 2 steps (100%) done`.
   `--allowed-rules` brání přepočtu dřívější extrakce kvůli přesunutému kódu.
   Úplné četnosti včetně vzácných a prázdných sjednocených výrazů patří pouze
   do `resources/mimic/unlinked-expressions-{model}.parquet`, kterou agenti
   nečtou a která se necommituje. Veřejná tabulka
   `results/unlinked_expressions/{model}.parquet` obsahuje všechny neprázdné
   výrazy s aspoň 10 zprávami a současně 1 % celé kohorty:
   `max(10, ceil(notes / 100))`, dnes 3 317 z 331 604 zpráv.
   Sloupce obou tabulek jsou `mention_type` (problem, test, treatment),
   `expression` (malá písmena, sjednocené mezery, spojovník jako mezera,
   bez apostrofu), `notes` (počet zpráv) a `mentions` (počet označení).
   Řadí se podle typu, sestupného počtu zpráv a výrazu.

   Manifest `results/unlinked_expressions/{model}.json` nese otisky obou
   tabulek, kohorty, nálezů, manifestu extrakce, dvou configů a prostředí.
   Počty `links` musí přesně odpovídat extrakci ještě před zápisem tabulek.
   Zkontroluj `minimum_notes = 3317`, nejmenší veřejné `notes >= 3317`
   a `environment.source.dirty = false`. R ověří otisk veřejného parquetu
   a vytvoří `results/analysis/unlinked-expressions.tex` (deset výrazů na typ)
   a `unlinked-counts.tex` (počty propojení a pokrytí označení veřejnými výrazy)
   se sidecary obou parquetů a manifestů. Modely stojí vedle sebe bez pořadí.
   Výraz mimo slovník není chyba modelu ani slovníku: slovník má omezený
   rozsah extrakce a neobsahuje například laboratorní a zobrazovací vyšetření.
   Slovník se tímto krokem nemění. Smoketest krok nespouští, nálezy modelů nemá.

15. **Rozbor chyb extrakce po vrstvách.** Samostatný krok jednou projde kohortu
   slovníkem a asertací, uchová i vyřazené zmínky a spojí je s hotovými nálezy
   všech tří cest a referencí. Modely znovu nespouští a slovník, pravidla ani
   výsledky evaluace nemění. Reálný běh spouští pouze uživatel mimo agenty,
   z čisté větve s dostupnými daty:

   ```bash
   systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 /usr/bin/time -v -o /tmp/s85-errors.time \
     pixi run --frozen snakemake --cores 1 --config mode=mimic --allowed-rules analyze_extraction_errors -- results/extraction_errors/manifest.json
   pixi run --frozen analysis-extraction-errors results/extraction_errors results/analysis
   ```

   `--allowed-rules` zabrání přepočtu starších kroků, jejichž otisk kódu změnilo
   sdílení pomocníků. Průběh je v
   `logs/extraction_errors/analyze_extraction_errors.log`, každých 50 000 zpráv.
   Smoketest provede stejný rozbor pouze nad syntetikou a cestou `rules`.

   Veřejné soubory v `results/extraction_errors/` mají společné sloupce
   `category`, `entity_class`, `entity` a `selected` (výběr z configu):

   - `errors.parquet`: `method`, `outcome` (`tp`, `fp`, `fn`), `cause`, `layer`
     (`entity`, `assertion`, `slot`, NULL bez signálu) a `pairs`. Každé FN má
     právě jednu příčinu: `model_missed`, `other_category`, stav vyřazené
     zmínky (`hypothetical`, `family_history`, `negated`), nebo `no_term`.
     Nalezené TP i FP mají stejně určené podezření: `uncertain`,
     `contradicted` (jinde popřená), `other_category`, nebo `unexplained`.
     Pořadí je prioritou při souběhu. Podezření u FP se vykládá proti TP;
     nález bez kódu sám o sobě nedokazuje chybu extrakce.
   - `expressions.parquet`: `expression`, `pairs`, `coded`, `sole_pairs`,
     `sole_coded`. Jen počítané zmínky pravidel v ověřované kategorii;
     `sole_*` počítá dvojice s právě jedním různým výrazem v této kategorii.
     `expression` je výraz z configu ve sjednoceném pravopisu: malá písmena,
     spojovník jako mezera, bez apostrofu; samostatná zkratka zachová zápis
     slovníku, například `COPD`. Nejde o řetězec ze zprávy.
   - `cues.parquet`: `status`, `cue`, `pairs`, `coded`, `affirmed_pairs`,
     `affirmed_coded`. Počítají se dvojice s nejsilnějším netvrzeným stavem
     v ověřované kategorii, u každého různého rozhodujícího signálu jednou.
     Srovnávací `affirmed_*` patří tvrzeným dvojicím téže entity v kategorii
     a opakují se v každém jejím řádku. Signál vybírá asertace: nejbližší
     před zmínkou, za ní, předpona či přípona (`<affix>`) a rodinný oddíl
     (`<family_section>`). Část rodinných oddílů se počítá pod `family`
     z nadpisu: před malým písmenem pokračuje stejný úsek textu.
   - `manifest.json`: otisky tří veřejných souborů, soukromé evidence,
     nálezů cest, reference, kohorty a šesti configů, počet zpráv a prostředí.

   Výrazy a signály pocházejí z configu, proto se na ně nevztahuje práh
   pro zveřejnění popisků z textu zpráv. Soukromá tabulka
   `resources/mimic/extraction-evidence.parquet` obsahuje `note_id`, `category`,
   `entity_class`, `entity`, `status`, `cue` (NULL u tvrzeného stavu),
   `expression`, `mentions` (počet shodných dokladů) a `start` (první pozice
   od nuly). Text zprávy neobsahuje, necommituje se a agenti ji nečtou.
   R vytvoří čtyři tabulky `extraction-false-negatives.tex`,
   `extraction-false-positives.tex`, `extraction-error-expressions.tex`
   a `extraction-error-cues.tex` se sidecary provenance v `results/analysis/`.
   Všechny používají `selected`; výrazy mají pět největších počtů bez kódu
   ze `sole_*` v kategorii a signály pět největších součtů `coded` ve stavu.
   Srovnávací podíl tvrzených je průměr `affirmed_coded / affirmed_pairs`
   vážený `pairs`, jen přes řádky s nenulovým `affirmed_pairs`.

   Kontrola proti S78: pro každou cestu a entitu součty odpovídají
   `entities.parquet` evaluace pro `statuses = counted`, `era` NULL:
   `tp = both`, `tp + fp = text`, `tp + fn = reference`.
   „Výraz nenalezen“ nerozliší mezeru slovníku od mlčící zprávy.
   Lék platně uvedený jen doma a zároveň popřený v nemocnici patří slotu;
   model, který vynechal zmínku vyřazenou asertací, patří asertaci.
   Reference léků zachycuje objednávky, nikoli podání.

   Uživatel může mimo agenty vybrat příklady FN podle příčiny. Následující
   DuckDB dotaz pro diagnózy a cestu Stanza vrátí pouze odkazy na popřené
   zmínky. `cause = 'negated'` lze změnit na `family_history` nebo
   `hypothetical`. Výběr je automaticky omezený hashem, nejde o ruční anotaci;
   text ani odkazy se nevkládají do chatu nebo veřejných souborů.

   ```sql
   WITH strength(status, rank) AS (
       VALUES ('affirmed', 0), ('uncertain', 1), ('hypothetical', 2),
              ('family_history', 3), ('negated', 4)
   ), evidence AS (
       SELECT * FROM 'resources/mimic/extraction-evidence.parquet'
       WHERE entity_class = 'diagnoses'
   ), mentions AS (
       SELECT note_id, entity, min(rank) AS strongest,
              min(rank) FILTER (WHERE category = 'diagnoses') AS here,
              bool_or(category != 'diagnoses' AND rank <= 1) AS elsewhere
       FROM evidence JOIN strength USING (status) GROUP BY ALL
   ), missing AS (
       SELECT r.note_id, r.entity,
              CASE WHEN m.here <= 1 THEN 'model_missed'
                   WHEN m.elsewhere THEN 'other_category'
                   WHEN m.strongest IS NULL THEN 'no_term'
                   ELSE s.status END AS cause
       FROM 'resources/mimic/extraction-reference.parquet' r
       LEFT JOIN mentions m USING (note_id, entity)
       LEFT JOIN strength s ON s.rank = m.strongest
       WHERE r.entity_class = 'diagnoses' AND NOT EXISTS (
           SELECT 1 FROM 'resources/mimic/entity-extraction-stanza-i2b2.parquet' f
           WHERE f.note_id = r.note_id AND f.entity = r.entity
                 AND f.category = 'diagnoses'
       )
   )
   SELECT m.note_id, m.entity, min(e.start) AS start
   FROM missing m JOIN evidence e USING (note_id, entity)
   WHERE m.cause = 'negated' AND e.status = m.cause
   GROUP BY m.note_id, m.entity
   QUALIFY row_number() OVER (PARTITION BY m.entity ORDER BY hash(m.note_id)) <= 5;
   ```

16. **Rozbor chyb klasifikace a vliv normalizace.** Výpočet používá hotové
   predikce, netrénuje ani nevybírá model. Syntetické ověření:

   ```bash
   ./smoketest.sh
   ```

   Oba výstupy vzniknou v `build/smoketest/experiment/`.

   Reálný běh spouští jen uživatel mimo prostředí agentů z checkoutu, kde
   už jsou kohorta, predikce i veřejné evaluace. Po review spusť:

   ```bash
   systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 /usr/bin/time -v -o /tmp/s84.time \
     pixi run --frozen snakemake --cores 1 --config mode=mimic --allowed-rules error_analysis normalization_quality -- \
     results/experiment/classification_errors.parquet results/experiment/normalization_quality.parquet
   pixi run --frozen analysis-metrics results/experiment results/analysis
   ```

   Očekávaný konec výpočtu je `2 of 2 steps (100%) done`; průběh rozboru je
   v `logs/experiment/error_analysis.log`. Volba `--allowed-rules` zabrání
   přepočtu starších kroků.

   Veřejné soubory v `results/experiment/`:

   - `classification_errors.parquet`: počty pro řádek, diagnózu, výsledek
     (`tp`, `fp`, `fn`, `tn`) a nejsilnější stav zmínky, včetně nul;
   - `variant_errors.parquet`: počty podle variant názvů z configu a výsledku,
     každá varianta se počítá nejvýš jednou na zprávu;
   - `classification_errors_manifest.json`: otisky kohorty, splitu, čtyř
     configů, evaluací a všech tří výstupů, prostředí běhu;
   - `normalization_quality.parquet` a `normalization_quality_manifest.json`:
     stávající odhady kvality a párových rozdílů s 95% intervaly, samostatně
     pro `en-classical-nonorm`, `en-classical-novariants` a `en-classical`.

   `results/analysis/` obsahuje `false-positives.tex`, `false-negatives.tex`,
   `true-positives.tex`, `variant-errors.tex`, `normalization-effect.tex`
   a `normalization-effect.pdf`, každý s původem v `.meta.json`.
   Dolní přesnost je `tp / (tp + fp)`, horní
   `(tp + fp_affirmed + fp_uncertain) / (tp + fp)`. Jde o scénář chybějících
   kódů, nikoli meze skutečné přesnosti ani interval spolehlivosti.
   Nejsilnější zmínka má pořadí `affirmed`, `uncertain`, `hypothetical`,
   `family_history`, `negated`; `absent` znamená, že ji slovník nenašel.
   Hlavičky „FP s“, „FP bez“, „FN s“ a „FN bez“ v tabulce variant znamenají
   model s přepisem variant včetně opravy překlepů a model bez tohoto přepisu;
   rozdíl modelů není čistým účinkem zkratek.

   Soukromý `resources/mimic/classification-errors.parquet` nese jen FP a FN:
   `row_id`, `fold`, `note_id`, `diagnosis`, `outcome`, `mention`,
   `mention_start` (pozice od nuly, NULL bez zmínky) a `score`. Text neobsahuje
   a nepatří do commitu. Krátké ukázky vybere uživatel v terminálu mimo
   agenty; kategorie jsou automatické, nejde o ruční anotaci. Z hlavního
   checkoutu lze získat pevný výběr podle hashe, bez hledání vhodných příkladů:

   ```bash
   pixi run --frozen mediparse-data-access-check && pixi run --frozen python -c "
   import duckdb
   for row in duckdb.sql('''
   SELECT e.diagnosis, e.outcome, e.mention, round(e.score, 3),
          substr(c.text, greatest(1, coalesce(e.mention_start, 0) - 200), 500)
   FROM 'resources/mimic/classification-errors.parquet' e
   JOIN 'resources/mimic/cohort.parquet' c USING (note_id)
   WHERE e.row_id = 'en-classical' AND e.outcome = 'fp' AND e.mention = 'affirmed'
   QUALIFY row_number() OVER (PARTITION BY e.diagnosis ORDER BY hash(e.note_id)) <= 5
   ''').fetchall(): print(*row, sep='\n', end='\n----\n')"
   ```

   Podle potřeby změň `fp` na `fn` a stav zmínky. Bez nalezené zmínky dotaz
   ukáže začátek zprávy. Vybrané úryvky patří pouze do `thesis/excerpts/`.

17. **Kalibrace modelů a micro-F1.** Skórování validace používá uložené modely
   a stejné validační pacienty jako trénink. Plattův i izotonický převod se učí
   po foldech jen na validaci; Brier a ECE se měří na testu. Společný hlavní
   převod vybírá nejnižší průměr validačního Brierova skóre přes modely,
   diagnózy a foldy, při shodě Plattův. V každém foldu se pro výběr použije
   vnitřní dělení validačních pacientů podle diagnózy: pět částí a seed 0
   z `config/calibration.json`. Převod se učí na čtyřech částech a měří na páté;
   chyba se počítá přes všechny odložené zprávy. Syntetické ověření:

   ```bash
   CI=true ./smoketest.sh
   ```

   V `build/smoketest/experiment/` vzniknou `calibration.parquet`,
   `calibration_bins.parquet` a `calibration_manifest.json`; obě tabulky kvality
   nově obsahují micro-F1.

   Reálný běh spouští jen uživatel mimo prostředí agentů z checkoutu s hotovými
   modely, kohortou, splitem, lemmaty, predikcemi a manifesty tréninku,
   inference i evaluace. Nejdřív spusť plán se stejnými cíli:

   ```bash
   pixi run --frozen -e gpu snakemake -n --resources gpu=1 --config mode=mimic --forcerun normalization_quality --allowed-rules score_validation calibration_table quality_table normalization_quality -- results/experiment/calibration.parquet results/experiment/quality.parquet results/experiment/normalization_quality.parquet
   ```

   Plán musí mít přesně 18 jobů: 15× `score_validation` a po jednom
   `calibration_table`, `quality_table` a `normalization_quality`. Jiný počet
   znamená chybějící vstup nebo nepřeplánovanou tabulku. `--forcerun` je nutný,
   protože Snakemake u tabulky převzaté z gitu nezná kód, kterým vznikla, a sám
   ji nepřeplánuje. Potom spusť:

   ```bash
   pixi run --frozen -e gpu snakemake --cores 1 --resources gpu=1 --config mode=mimic --forcerun normalization_quality --allowed-rules score_validation calibration_table quality_table normalization_quality -- results/experiment/calibration.parquet results/experiment/quality.parquet results/experiment/normalization_quality.parquet
   pixi run --frozen analysis-metrics results/experiment results/analysis
   ```

   Očekávaný konec výpočtu je `18 of 18 steps (100%) done`. Síť skóruje na GPU.
   `--allowed-rules` zabrání přetrénování modelů i přepočtu dřívější inference
   a evaluace kvůli změně otisku kódu. Prahy a původní predikce se nemění.

   Máš-li už hotová skóre validace, přepočítej jen `calibration_table` a výstupy R:

   ```bash
   pixi run --frozen -e gpu snakemake -n --resources gpu=1 --config mode=mimic --forcerun calibration_table --allowed-rules calibration_table -- results/experiment/calibration.parquet
   pixi run --frozen -e gpu snakemake --cores 1 --resources gpu=1 --config mode=mimic --forcerun calibration_table --allowed-rules calibration_table -- results/experiment/calibration.parquet
   pixi run --frozen analysis-metrics results/experiment results/analysis
   ```

   Plán musí mít přesně jednu úlohu, očekávaný konec výpočtu je
   `1 of 1 steps (100%) done`. I tento reálný běh spouští jen uživatel.

   Veřejné soubory v `results/experiment/`:

   - `calibration.parquet`: Brier a ECE jako průměr ± výběrová SD foldů pro
     každý hlavní model, diagnózu a převod (`method`); `validation_brier_mean`
     je průměr validační chyby přes foldy;
   - `calibration_bins.parquet`: neprázdná pásma 15 stejně širokých, zprava
     uzavřených intervalů, sloučená přes foldy pro každý převod (`method`),
     s počty a hotovými podíly;
   - `calibration_manifest.json`: otisky kohorty, splitu, evaluací, validací
     a obou tabulek, počet pásem a prostředí běhu; `plan_sha256` je otisk
     plánu kalibrace, `validation_brier` obsahuje pro každý převod chyby
     po foldech (průměr přes modely a diagnózy), `primary_method` vybraný převod;
   - `<řádek>/fold-<k>/validation_manifest.json`: původ validačních skóre;
   - `quality.parquet` a `normalization_quality.parquet` s manifesty:
     obnovené tabulky kvality včetně micro-F1 a jeho 95% intervalu.

   `results/analysis/calibration.tex` a `calibration.pdf` mají sidecary
   `.meta.json`; mapa modelů obsahuje i micro-F1. Brier srovnávej mezi modely
   u téže diagnózy, protože závisí také na její četnosti. Tabulka má sloupec
   „Převod“, graf mřížku diagnóza × převod.

   Společná volba používá i pacienty, kteří jsou v testu jiných foldů. Z chyb
   po foldech ověř, zda všechny foldy volí stejně; jinak tuto výhradu přiznej
   v práci. Přiznej také, že izotonický převod přibyl po zjištění prohnutí
   Plattovy křivky na testu. Výběr výsledky testu nečte a malý rozdíl bez
   intervalu nedokládá převahu. AUC zůstává ze syrových skóre.

   Soukromá skóre `resources/mimic/validation-<řádek>-fold-<k>.parquet`
   obsahují predikce po zprávách a nepatří do commitu. Logy skórování jsou
   v `logs/experiment/<řádek>/fold-<k>/score_validation.log`, log tabulky
   v `logs/experiment/calibration_table.log`.

Validace selže, pokud otisk CSV nesouhlasí s configem, tabulka nejde rozbalit, nemá hlavičku ani záznam nebo
končí neuzavřeným polem v uvozovkách. Takhle vypadá useknutý gzip nebo rozbitý
CSV. Počet záznamů se nepočítá z fyzických řádků, protože text zpráv má
zalomení uvnitř polí v uvozovkách. Záznam končí tam, kde je od začátku souboru
sudý počet uvozovek.
Počty v manifestu odpovídají počtům, které uvádí dokumentace MIMIC.

Tabulky MIMIC-IV a MIMIC-IV-Note jsou `.csv.gz`, MIMIC-IV-Ext-BHC je nekomprimované
`.csv`. Validace i převod rozhodují podle přípony, takže poškozený gzip neprojde
jako prosté CSV. Jméno tabulky je jméno souboru bez přípony.

Převod čte CSV po blocích, takže paměť drží jen jeden blok i u `discharge`.
Všechny sloupce zůstávají řetězce a prázdná hodnota je NULL, takže parquet je
bezeztrátová kopie CSV: kód `0389` si nechá úvodní nulu. Typy sloupců přiřadí
až dotazy nad parquetem. Počet záznamů a jména sloupců z převodu se porovnají
s inventářem validace. Převod také znovu spočte SHA-256 čteného CSV a porovná ho s inventářem; CSV vyměněné se starším mtime odmítne před zápisem vazby a vyžádá novou validaci. Pokud se tvar nebo otisk liší, krok skončí chybou a Snakemake výstup smaže.
Počty tak ověřují dvě nezávislé metody: parita uvozovek ve validaci a parser
pyarrow v převodu. Krok nad reálnými daty se spouští ručně; testy běží nad malými
syntetickými `.csv.gz`.

Řetěz původu je tedy config → ověřené CSV v inventáři → vazba CSV a parquetu
→ znovu ověřený parquet u konzumenta. Syntetický smoketest zapisuje stejné
vazby se zdrojem `https://mediparse.invalid/synthetic/<tabulka>`; protože
nemá zdrojové CSV, oba otisky ve vazbě patří syntetickému parquetu.
EDA rozpoznává svůj syntetický adresář nadále pomocí `synthetic.json`.

Kroky převodu, kohorty, reference extrakce, označování a extrakce zmínek, extrakce pohlaví, měření nesouladu textu a tabulky, evaluace extrakce, měření nákladů extrakce, počítání výrazů mimo slovník, rozboru chyb extrakce, měření asertace, splitu, tréninku, evaluace, rozboru chyb a inference odmítnou neoznačený
datový vstup, pokud je neprázdná některá blokující proměnná z
[`data_access.json`](../src/mediparse/domain/data_access.json).
Stažení a inventář tabulek pod neprázdnou blokující proměnnou ze stejných
pravidel odmítnou běh ještě před přístupem ke vstupním souborům.
Smoketest zapisuje značku `synthetic.json` do `build/smoketest/parquet/`
i `build/smoketest/`.

Nový tvar veřejných manifestů a provenance EDA se nad reálnými daty vytvoří
při společném uživatelském přepočtu po S39c3.

Před prvním reálným renderem EDA po této změně je nutné převést tabulky znovu (`snakemake parquet_mimic --config mode=mimic`), aby každý čtený parquet měl ověřitelnou vazbu původu.

## Přepočet po změně kódu

Každé pravidlo s Python skriptem má v `params.code` SHA-256 kódu dosažitelného
importy tohoto skriptu uvnitř balíčku `mediparse`, včetně transitivních importů
a importů pod `TYPE_CHECKING`. Otisk zahrnuje také samotný skript a všechna
ne-Python data balíčku mimo `__pycache__` (například SQL kohorty a pravidla přístupu
k datům). Pokud má výstup v `.snakemake/metadata` daného pracovního adresáře
použitelný záznam (formát 6 nebo novější), změna otisku naplánuje přepočet
pravidla a navazujících výstupů.
Změna nesouvisejícího Python modulu jej nespustí. Python se otiskuje přes AST:
komentáře, prázdné řádky a formátování otisk nemění, změna kódu nebo docstringu ano.
Data balíčku se otiskují po bajtech.

Stejně tak `synthetic_mimic` nese v `params.manifest_sha256` otisk obsahu
`results/mimic/manifest.json`, takže nová validace přeplánuje smoketest
u výstupů s použitelnými metadaty.

`inventory_mimic_table` má v `params.code` otisk bajtů `inventory.sh`, takže změna
validace obnoví inventáře. `download.sh` se nesleduje: změna stahovacího skriptu
nemá znovu stahovat již ověřené a chráněné soubory. Otisk nepokrývá verze knihoven
z `pixi.lock`; po jejich změně je třeba dotčená pravidla vynutit přes `--forcerun`.
Nepokrývá ani dynamické importy přes `importlib` (dnes jen `translation_script.py`,
mimo pipeline). Smoketest v kontejneru nadále používá `--forceall`, protože
metadata `.snakemake/` mezi běhy kontejneru nepřetrvávají.

Bez použitelných metadat Snakemake změnu `params.code` nerozpozná. To platí
pro nový klon nebo worktree, po smazání `.snakemake/`, pro výstupy přenesené
například na MetaCentrum i pro výstupy vytvořené mimo Snakemake. V takovém případě
se přepočet dotčeného pravidla vynutí přes `--forcerun <pravidlo>`.

Při vědomém převzetí existujících výstupů lze pro daný běh použít
`--rerun-triggers mtime input code`: vypustí spouštěč `params`, tedy i sledování
ostatních parametrů pravidel. Volba `--touch` místo výpočtu označí existující
výstupy naplánovaných pravidel jako aktuální a uloží metadata, jako by pravidla
proběhla; chybějící výstup jen ohlásí varováním, nevytvoří ho a skončí úspěchem.
Metadata pak připisují výstupy dnešnímu kódu; skutečný původ dál nesou manifesty
běhů s commitem. Volbu proto použij jen při vědomém rozhodnutí přepočet přeskočit.

Po změně kódu, která nemění výpočet (například sjednocení zápisu tabulek v S78d),
označí uživatel hotové výstupy za aktuální v hlavním checkoutu:

1. **Před `git pull`** spusť celý příkaz nad všemi cíli:

   ```bash
   pixi run --frozen snakemake -n --config mode=mimic -- experiment \
     results/sex_extraction/manifest.json \
     results/text_table_gap/manifest.json \
     results/extraction_evaluation/manifest.json \
     results/extraction_errors/manifest.json \
     results/extraction_costs/costs.parquet \
     results/unlinked_expressions/stanza-i2b2.json \
     results/unlinked_expressions/clinical-mobilebert.json \
     results/assertion/development.json \
     results/assertion/test.json \
     results/lemmatization/en.json
   ```

   Ukáže, co bylo zastaralé už dřív; `--touch` skryje i tyto důvody, proto
   u každého takového kroku nejdřív rozhodni, zda ho opravdu nepřepočítat.
2. **Po `git pull`** spusť tentýž příkaz, místo `-n` dej `--touch`, se všemi cíli
   najednou. Změní se také čas souborů, takže vynechaný navazující cíl by mohl
   zůstat zastaralý.
3. Znovu spusť tentýž příkaz z bodu 1 s `-n`. Zbýt smí jen kroky s chybějícím
   výstupem a kroky, které na nich závisejí.

Nový samostatný cíl mimo pravidlo `experiment` přidej do seznamu.

Finální přepočet musí použít `--forceall`, protože označené kroky už Snakemake
za zastaralé nepovažuje.

První běh po merge S39c3 naplánuje přepočet všech pravidel s novým `params.code`
jen u výstupů s použitelným záznamem metadat. Před jednorázovým přepočtem uživatel
spustí `pixi run --frozen snakemake -n parquet_mimic build_cohort --config mode=mimic` a zkontroluje,
že `reason` uvádí „Params have changed“. Jinak přepočet vynutí:

```bash
pixi run --frozen snakemake parquet_mimic build_cohort --forcerun inventory_mimic_table parquet_mimic_table build_cohort --config mode=mimic
```

Uživatel tak jednou skutečně přepočítá validaci, parquety a kohortu a poté
znovu vyrenderuje EDA, aby výstupy zahrnovaly změny S39c1 a S39c2.

## Tabulky

Stav podle manifestu. Velikost je velikost staženého souboru, u `.csv.gz` komprimovaná, u BHC nekomprimovaná.

| Tabulka | Projekt a modul | Záznamů | MB | Sloupců |
|---|---|---:|---:|---:|
| `discharge` | MIMIC-IV-Note 2.2 `note` | 331 793 | 1 139,2 | 8 |
| `radiology` | MIMIC-IV-Note 2.2 `note` | 2 321 355 | 781,8 | 8 |
| `mimic-iv-bhc` | MIMIC-IV-Ext-BHC 1.2.0 | 270 033 | 2 726,5 | 5 |
| `admissions` | MIMIC-IV 3.1 `hosp` | 546 028 | 19,9 | 16 |
| `d_icd_diagnoses` | MIMIC-IV 3.1 `hosp` | 112 107 | 0,9 | 3 |
| `d_icd_procedures` | MIMIC-IV 3.1 `hosp` | 86 423 | 0,6 | 3 |
| `diagnoses_icd` | MIMIC-IV 3.1 `hosp` | 6 364 488 | 33,6 | 5 |
| `omr` | MIMIC-IV 3.1 `hosp` | 7 753 027 | 44,1 | 5 |
| `patients` | MIMIC-IV 3.1 `hosp` | 364 627 | 2,8 | 6 |
| `pharmacy` | MIMIC-IV 3.1 `hosp` | 17 847 567 | 525,7 | 27 |
| `prescriptions` | MIMIC-IV 3.1 `hosp` | 20 292 611 | 606,3 | 21 |
| `procedures_icd` | MIMIC-IV 3.1 `hosp` | 859 655 | 7,8 | 6 |
| `services` | MIMIC-IV 3.1 `hosp` | 593 071 | 8,6 | 5 |

Celkem je to 5,90 GB staženo, z toho 3,17 GB komprimovaných tabulek MIMIC-IV a MIMIC-IV-Note. Jména sloupců jsou v manifestu.

## Co z toho plyne

- **Zprávy jsou drtivá většina objemu tabulek MIMIC-IV a MIMIC-IV-Note.** `discharge` a `radiology` tvoří 60 %
  komprimovaných tabulek MIMIC-IV a MIMIC-IV-Note. Převod na parquet (S19) se proto vyplatí hlavně u nich.
- **Propouštěcí zpráva patří k hospitalizaci.** `discharge` má 331 793 záznamů
  a `admissions` 546 028. Kolik hospitalizací zprávu má, ukáže teprve spojení
  přes `hadm_id`, ne počty souborů.
- **Labelů je víc než zpráv.** `diagnoses_icd` má v průměru 11,7 kódu na
  hospitalizaci (6 364 488 / 546 028). Jedna zpráva tak nese víc diagnóz
  a klasifikace je multilabel.
- **Kódy ICD mají dvě verze.** `d_icd_diagnoses` a `diagnoses_icd` nesou sloupec
  `icd_version`, proto se ICD-9 a ICD-10 musí sjednotit (S22).

## Co validace neověřuje

Validace ověřuje jen soubory: úplnost, otisk, tvar CSV, počty a schéma.
Hodnoty ve sloupcích, chybějící hodnoty ani vazby mezi tabulkami nekontroluje.
Převod je jen kopie a hodnoty také nekontroluje. To patří ke krokům nad
parquetem (S20, S20a).
