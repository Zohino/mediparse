# Specifikace syntetického korpusu

Syntetický korpus napájí smoketest a demo pipeline: anglické propouštěcí zprávy
v počtu `patients.notes` a jejich české protějšky. Zprávy nejsou z MIMIC, ale
strukturou odpovídají MIMIC-IV-Note, aby je zpracovával tentýž kód jako reálná data.

Tento dokument je závazná specifikace. Verzí specifikace je commit tohoto souboru
a `provenance.json` korpusu na něj odkazuje. Číselné parametry plánu drží
`config/synthetic_plan.json` jako jediný zdroj; specifikace na ně odkazuje klíči
a vlastní hodnoty uvádí jen tam, kde v configu nejsou.

## Postup

1. **Plán.** Deterministický vzorkovač s pevným seedem vylosuje pro každou zprávu
   plán (`resources/synthetic/plans.jsonl`).
2. **Verbalizace.** Model převede plán do textu podle šablony instrukcí v repu.
3. **Kontrola souladu.** Automatické kontroly ověří text proti plánu. Zpráva, která
   neprojde, se napíše znovu ze stejného plánu.
4. **Audit.** Autor lokálně ověří, že korpus nesdílí s MIMIC-IV-Note žádný úsek
   textu ani pacienta. Do repa smí jen auditovaný korpus.

## Požadavky

| | Požadavek |
|---|---|
| R1 | Licence: korpus jde zveřejnit pod licencí repozitáře (MIT). |
| R2 | Bez textu MIMIC: nulový překryv 13-gramů slov s referencí (viz [Audit](#audit-a-brána)). |
| R3 | Strukturní věrnost: preambule, sekce, podnadpisy, de-identifikační značky, délky a vztah labelu a textu odpovídají agregátům MIMIC-IV-Note; výjimkou je vědomě zkrácený narativ. |
| R4 | Labely: každá zpráva nese labely pěti diagnóz; vztah labelu a textu má řízený šum. |
| R5 | Skupinová struktura: část pacientů má víc zpráv, aby rozdělení dat podle pacienta mělo co oddělovat. |
| R6 | Párovost: každá česká zpráva má anglický protějšek se stejným `note_id`, pacientem a labely. |
| R7 | Provenance: generování je zaznamenané tak, aby šlo zopakovat se stejnými vlastnostmi korpusu, ne se stejným textem. |
| R8 | Doba běhu: smoketest nad korpusem proběhne nejvýše za několik hodin. |

## Záznam zprávy

| Pole | Typ | Význam |
|---|---|---|
| `note_id` | řetězec | `subject_id-DS-k`, kde `k` je pořadí zprávy pacienta (skladba MIMIC-IV-Note) |
| `subject_id` | celé číslo | syntetický pacient, od `patients.first_subject_id` (90 000 001) výše |
| `text` | řetězec | text zprávy |
| labely | logická hodnota | `diabetes`, `copd`, `ckd`, `pneumonia`, `atrial_fibrillation` |

## Plán

Plán zprávy (`NotePlan`) určuje `note_id`, `subject_id`, labely, pohlaví,
přítomnost věkové značky, přítomné sekce a podnadpisy, délku narativu a její
rozdělení do sekcí, počet narativních značek a zmínky diagnóz se statusem
a sekcemi. Parametry jsou v configu:

| Oblast | Klíč configu |
|---|---|
| seed | `seed` |
| pacienti a počet zpráv | `patients` |
| prevalence a společný výskyt labelů | `labels` |
| sekce, podnadpisy, délka narativu, pohlaví, věková značka | `structure` |
| zmínky, klíčová slova, negace | `mentions` |

Čísla `labels` (prevalence a společný výskyt) a `mentions.diagnoses.*.given_positive`
a `given_negative` pocházejí z exportu sešitu 8
(`results/eda/8-mentions/parametry-syntetiky.json`), který zapisuje vlastní vstupní
korpus po potlačení. Do configu je převezme příkaz
`pixi run synthetic-parameters` (`mediparse-synthetic-parameters`), který z nich
odvodí i `patients.notes` pravidlem níže; ručně se tyto hodnoty nepřepisují.

Pravidla vzorkování, která config sám nevyjadřuje:

- Chronické diagnózy (`diabetes`, `copd`, `ckd`, `atrial_fibrillation`)
  platí pro všechny zprávy pacienta; akutní `pneumonia` se u dalších zpráv losuje
  podmíněně.
- Počet zpráv (`patients.notes`) je nejmenší stovka, při níž má nejvzácnější label
  v pětině korpusu očekávaně aspoň 5 pozitivních zpráv, tedy
  N = 100 · ⌈25 / (100 · p_min)⌉; jinak by metriky a prahy jednotlivých labelů byly
  nedefinované nebo degenerované. Hodnotu zapisuje příkaz převzetí parametrů.
- Výskyt každé sekce se losuje nezávisle; pořadí sekcí je pořadí v configu.
- Z podnadpisů v jedné skupině configu (vylučující se varianty) se losuje nejvýše
  jeden.
- Zmínka u pozitivního labelu má status `affirmed`; u negativního se losuje
  z `mentions.negative_statuses` (`negated`, `family_history`, `uncertain`,
  `affirmed_uncoded`). Zmínka `affirmed_uncoded` nikdy nestojí v Discharge
  Diagnosis, zmínka `family_history` stojí ve Family History, je-li v plánu.

## Pravidla verbalizace

Verbalizuje `claude-sonnet-5-5` s úsilím `medium` v Claude Code, každou zprávu
samostatný subagent s čistým kontextem. Vstupem je zadání, které kód vyrobí ze
šablony instrukcí `config/verbalization_template.md`, z plánu zprávy a z configu
vzorkovače; model dostane přesně tento text, protože si ho subagent vyrenderuje sám
(`mediparse-verbalization-prompt <note_id>`) a zprávu rovnou uloží. Zadání je
anglicky, stejně jako text zprávy.
Model rozhoduje jen o povrchové podobě textu, tedy o formulacích a klinických
detailech konzistentních s plánem. O struktuře ani labelech nerozhoduje.

**Preambule.** Pole preambule a druh jejich hodnoty deklaruje `structure.preamble`:
`deid` je `___`, `sex` je `F` nebo `M` podle pohlaví z plánu a `text` volí
verbalizace v souladu s plánem (Service). Dnes osm polí ve čtyřech řádcích po
dvou; řádky deklaruje `structure.preamble` jako seznam řádků polí. Párování se
záměrně liší od šablony MIMIC (R2), kontroly čtou pole podle jména, ne podle
pořadí. Počet nad MIMIC-IV-Note
(331 793 zpráv) potvrdil, že tato pole jsou v reálných zprávách téměř vždy
a stojí na řádku za jiným polem; Sex nese `M`/`F` v 99,99 % zpráv.

**Sekce a podnadpisy.** Kanonické hlavičky sekcí (`structure.sections[].header`)
právě v pořadí a výběru podle plánu, žádné jiné kanonické hlavičky. Hlavička stojí
na začátku řádku a končí dvojtečkou (`Brief Hospital Course:`), jako v MIMIC;
tělo sekce sahá do další hlavičky. Podnadpisy jen ty z plánu, uvnitř sekce, ke které
patří, ve stejném tvaru (`Facility:` na začátku řádku). Preambule stojí před první
hlavičkou.

**De-identifikační značky.** Jediná forma značky je `___`.

- Strukturní značky podle plánu: pole preambule s hodnotou `deid`, těla sekcí
  s `deid_body` (Social History, Followup Instructions), hodnoty podnadpisů
  s `deid_value` (Facility) a věková značka, je-li v plánu. Věková značka je `___` hned před `year old` nebo `y/o`
  (`___ year old`, `___-year-old`, `___ y/o`); bez věkové značky v plánu text věk
  neuvádí vůbec.
- Narativní značky: přesně `narrative_deid` z plánu, na místech, kde by text nesl
  chráněný údaj (jména, data, místa, instituce, telefonní čísla).
- Text nikdy neobsahuje číselný věk ani čitelné jméno, datum či místo.

**Délka.** Narativní sekce mají délku podle `section_words` z plánu (slova);
preambule, hlavičky a krátké sekce mají reálnou délku.

**Zmínky diagnóz.** Zmínka je výskyt klíčového slova diagnózy z
`mentions.diagnoses.<diagnóza>.keywords`, bez ohledu na velikost písmen,
ohraničený hranicemi slov (definice EDA).

- Diagnóza bez zmínky v plánu: v textu není žádné její klíčové slovo, ani zkratka
  (například `AF`, `DM`, `COPD`). Pozitivní label bez zmínky smí model popsat
  nepřímo, například vývojem kreatininu nebo léčbou.
- Diagnóza se zmínkou: klíčové slovo stojí v sekcích z plánu.
- Slovník se překrývá: například „renal insufficiency“ je klíčové slovo `ckd`,
  takže se nesmí použít tam, kde plán zmínku `ckd` nemá.
- Status `negated` a `family_history`: negační výraz z `mentions.negation.cues`
  stojí nejvýše `mentions.negation.window_chars` (40) znaků před klíčovým slovem
  ve stejné větě, aby zmínku zachytilo i pravidlo negace EDA.
- Status `uncertain`: zmínka je formulovaná jako nejistá nebo hypotetická, bez
  negačního výrazu z `mentions.negation.cues`.

**Volné úseky.** Hodnoty šablonových polí, obsah krátkých sekcí a formát řádků
léků formuluje model volně, aby korpus nereprodukoval šablony MIMIC (R2).

## Kontroly souladu

Kontroly jedné zprávy (výstupem jsou `note_id` zpráv k přegenerování):

1. Hlavičky sekcí odpovídají plánu včetně pořadí a jiné kanonické hlavičky se
   nevyskytují.
2. Strukturní značky stojí na všech místech, která určuje plán, a věková značka je
   v textu právě tehdy, když ji plán má; text neobsahuje číselný věk ani jinou
   formu značky než `___` (`[**`, `XXX`, podtržítka jiné délky). Pole Sex
   v preambuli odpovídá pohlaví z plánu a Service má hodnotu.
3. Pro diagnózu bez zmínky se v textu nevyskytuje žádné její klíčové slovo; pro
   diagnózu se zmínkou alespoň jedno v plánovaných sekcích.
4. Sekce Discharge Diagnosis obsahuje klíčové slovo diagnózy právě tehdy, když to
   plán určuje.
5. Délka narativu zprávy se od součtu délek sekcí v plánu liší nejvýš o
   `structure.narrative.note_tolerance` (relativní, dnes ±20 %). Narativ se měří
   stejně jako v kontrolách korpusu. Bez téhle kontroly by medián korpusu závisel
   jen na tom, jak dlouze model píše, a zprávu mimo plán by smyčka přegenerování
   nepoznala.
6. U zmínek se statusem `negated` a `family_history` po odstranění negovaných
   úseků (výraz z `mentions.negation.cues`, nejvýš `mentions.negation.window_chars`
   znaků mimo `.`, `;` a konec řádku, pak klíčové slovo; pravidlo `negated_pattern`
   EDA) v textu klíčové slovo diagnózy nezbude; u zmínek `uncertain` naopak zbude.
   Statusy `affirmed` a `affirmed_uncoded` se nekontrolují: zadání verbalizace
   u nich negační výrazy neomezuje a falešná negace pravidla EDA je chyba pravidla,
   ne nesoulad s plánem.

Kontroly korpusu (tolerance NÁVRH, v configu):

| Vlastnost | Cíl | Tolerance |
|---|---|---|
| medián délky narativu | `structure.narrative.median_words` | `structure.narrative.median_tolerance` (relativní, dnes ±10 %) |
| σ logaritmu délky narativu | `structure.narrative.sigma` | `structure.narrative.sigma_tolerance` (absolutní, dnes ±0,1) |
| hustota narativních značek | `structure.narrative.deid_per_word` | `structure.narrative.deid_tolerance` (relativní, dnes ±15 %) |
| prevalence každého labelu | `labels.prevalence` | `labels.prevalence_tolerance` (relativní, dnes ±15 %) |

Kontroly korpusu měří text: narativ tvoří těla sekcí, které mají v plánu délku,
bez názvů podnadpisů; hustota značek je počet `___` v narativu bez věkové značky
na slovo narativu. Prevalence se počítá z labelů zpráv korpusu.

Kontroly jedné zprávy se týkají zpráv, které v korpusu jsou: zpráva bez plánu je
porušení, plán bez zprávy ne. Korpus bez zpráv kontroly korpusu nic neporušuje;
jakmile korpus nějaké zprávy má, musí být úplný (každý plán má zprávu) a teprve
pak se měří tolerance. Částečný korpus proto CI neprojde. Kontroly ověřují jen
explicitní vlastnosti textu, ne klinickou věrohodnost; tu posuzuje autor při
review. Kontroly běží jako příkaz pro smyčku přegenerování a jako test v CI nad
korpusem v repu.

## Audit a brána

- **Kritérium.** Nulový překryv 13-gramů slov po normalizaci
  `nfkc-lower-alnum-deid-v2` (NFKC, malá písmena, tokeny jsou souvislé úseky písmen
  a číslic, `___` je jeden token) a žádný syntetický `subject_id` mezi pacienty
  reference. Na straně korpusu se nepočítá 13-gram, který obsahuje štítek struktury:
  jméno pole preambule, hlavičku sekce nebo podnadpis z configu s dvojtečkou, bez
  ohledu na velikost písmen a bez písmene či číslice těsně před ním. Strukturu
  předepisuje config podle MIMIC, takže samotná preambule s `___` tvoří 13-gramy
  skoro každé propouštěcí zprávy. Text mezi štítky se audituje celý, i před prvním
  štítkem a ve zprávě bez rozpoznané struktury. Strana reference se neomezuje.
- **Reference.** Tabulky projektu `mimic-iv-note` v `config/mimic_tables.json`
  (discharge a radiology, MIMIC-IV-Note 2.2) s oficiálními otisky SHA-256. Audit
  odmítne soubory, které s nimi nesedí, dřív, než je začne číst.
- **Protokol.**
  1. Audit spouští autor lokálně, mimo CI a mimo relaci Claude Code
     (`pixi run audit-corpus ...`). Recept odmítne necommitnutý kód podle
     `GitRevision` (`SOURCE_PATHS`) s výjimkou auditovaného `resources/synthetic`,
     aby commit v záznamu auditu odpovídal kódu, který běžel. Necommitnuté výstupy
     v `results/` a `eda/_freeze/` audit neblokují.
  2. Výstupem jsou jen počty a `note_id` dotčených zpráv; pozice shod jdou do
     reportu mimo repozitář, shodný text se nevypisuje nikdy.
  3. Zpráva se shodou se napíše znovu ze svého plánu. Generátor se dozví jen
     `note_id`, ne proč ani kde byla shoda.
  4. Čistý audit zapíše `audit.json`: otisk korpusu, reference se jmény, otisky
     a počty řádků, metodu, štítky struktury, commit nástroje a datum.
- **Brána.** Hook při commitu a test v CI porovnají otisk korpusu, metodu,
  štítky struktury z configu a referenci s `audit.json` a otisk `audit.json`
  s `provenance.json`.
  Neauditovaný nebo změněný korpus ani korpus bez platné provenance neprojde.

## Uložení

Adresář `resources/synthetic/`:

| Soubor | Obsah |
|---|---|
| `plans.jsonl` | plány zpráv, společné pro oba jazyky |
| `en/<note_id>.txt` | jedna anglická zpráva na soubor, výstup verbalizace |
| `cs.parquet` | český korpus ve schématu kohorty, výstup sběru překladu |
| `labels.csv` | `note_id`, `subject_id` a labely, odvozené z plánů |
| `provenance.json` | záznam podle oddílu [Provenance](#provenance) |
| `audit.json` | záznam čistého auditu |

Vstup smoketestu ze souborů korpusu sestavuje S12a.

## Provenance

`provenance.json` obsahuje:

- seed vzorkovače a otisk jeho configu;
- model (`claude-sonnet-5-5`) a verzi Claude Code v době generování;
- datum generování a otisk zadání všech zpráv;
- commit této specifikace;
- otisk `audit.json`;
- u korpusu s `cs.parquet` část `translation`, viz [Český korpus](#český-korpus).

Otisky configu a `audit.json` jsou SHA-256 souborů tak, jak leží v repozitáři.
Otisk zadání pokrývá text, který model dostal, tedy šablonu instrukcí i věty, které
podle plánu skládá kód; má tvar otisku korpusu s `note_id` místo cesty. Provenance vzniká po čistém
auditu příkazem `mediparse-corpus-provenance` (`pixi run provenance-corpus <model>`):
model, verzi Claude Code, datum a commit specifikace dostane jako argumenty.
Recept ověří, že commit specifikace leží v `main`: rebase merge mění SHA, takže
změna specifikace se merguje dřív než korpus, který se na ni odvolává.
Ke korpusu, který neodpovídá svému auditu, provenance nevznikne. Brána odmítne
auditovaný korpus bez provenance i s provenance, která nenese otisk aktuálního
`audit.json`; korpus, `audit.json` a `provenance.json` se proto commitují spolu.

Stejný seed dává identické plány. Verbalizace je nedeterministická: nový běh dává
jiný text se stejnou strukturou, labely a zmínkami a s délkami v tolerancích.
Rozhodující verzí korpusu je ta uložená v repozitáři.

## Český korpus

Každá anglická zpráva se překládá do češtiny modelem `google/translategemma-27b-it`
(bfloat16, okno 2 048 tokenů jen pro vstup, `--output-beyond-window`, ADR D47;
průběžné plnění `--fill continuous`, ADR D48; dávka 256, teplota 0, karta s 80 GB). Páry sdílejí `note_id`, pacienta, labely
i plán; labely jdou z plánů, ne z textu překladu. Zprávy, které se do okna nevejdou,
se dělí po sekcích, blocích, řádcích, slovech a znacích a po překladu se skládají zpět.
Značky `___` se v celé zprávě nahradí číslovanými `[[n]]` od 1 a teprve pak se
dělí maskovaný text, aby rezerva na překlad platila pro skutečný prompt.
Číslování zůstává průběžné napříč částmi jedné zprávy a hlavička `requests.jsonl`
nese `"masking": "[[n]]"`. Plán je JSON Lines: první řádek obsahuje konfiguraci
modelu, dekódování a dělení, každý další jeden požadavek s tokeny,
`markers`, `content_chars` a příznakem `mid_section`. Plán je seřazený podle
`note_id`, části jedné zprávy jsou za sebou. Fakta o částech kryje otisk plánu.
Sběr překladů (`translation/collect.py`) čte proudově anglickou kohortu
(`--source`) a zapisuje atomicky český parquet (`--target`) ve schématu kohorty:
`language = cs`, pacient a labely ze zdrojového řádku, přeložený text. Zapíše jen
úplné výstupy aktuálních originálů a text normalizuje stejně jako hooky repa. Při
maskování vrátí každé `[[n]]`, i s mezerou uvnitř a s číslem navíc, na `___`
a před obnovou ohlásí po zprávách chybějící, přebývající a zdvojená čísla
(„Chybí značky [[n]]“, „Značky [[n]] navíc“, „Zdvojené značky [[n]]“); pořadí
čísel se nehlásí, protože český slovosled ho legitimně přehazuje. Vady značek
se pouze hlásí a zpráva se zapíše. Zprávu s uříznutou, prázdnou nebo anglickou
částí sběr bez opakování zapíše do `<workdir>/quarantine/` se seznamem vad
v `defects.json`, nikdy do korpusu. Karanténa sama kód návratu nemění; kód 1
znamená chybějící překlad, změněný originál, neplatný plán nebo zdroj.

Český korpus je validace překladu, ne kontrola obsahu: česká klíčová slova ani
negační výrazy se nehlídají. `mediparse-corpus-check` ověřuje:

- úplnost: korpus bez `cs.parquet` je v pořádku, jakmile existuje, musí mít
  každá anglická zpráva překlad a každý překlad anglický originál;
- neprázdnost překladu;
- poměr délky znaků češtiny k angličtině v rozmezí 0,8 až 1,6;
- soulad počtu značek `___` s originálem; značka je právě tři podtržítka, delší
  ani kratší řady se nepočítají.

Nesoulad počtu značek `___` se toleruje: je to realistická chyba překladu a labely
nezávisí na textu. Příkaz ho vypíše jako upozornění a neblokuje, `note_id` zpráv
s nesouladem se zapíší do provenance překladu (`marker_mismatches`) pro kontrolu;
vady značek karanténa nevyřazuje. Syntetický český korpus tak zastupuje surový
výstup překladu. Zpráva v karanténě v `cs.parquet` chybí, takže korpus odmítnou kontrola
úplnosti `mediparse-corpus-check` i provenance, přestože sběr skončil kódem 0.
Syntetický korpus se pak musí přeložit znovu nebo se zpráva musí vyřadit ze zdroje.
Na český korpus se uplatní tentýž audit proti MIMIC jako na anglický.

Provenance překladu je část `translation` v `provenance.json`: model, celá revize,
dtype, okno, `max_model_len`, dekódování, otisk `requests.jsonl`, použité běhy překladu
(začátek, otisky požadavků a skriptu, GPU, CUDA, verze balíčků, `batch` a `filling`), seřazená
`marker_mismatches` a `masking`, když výstupy nesly číslované značky; starší
provenance bez něj se načte. Vazba na `cs.parquet` pak porovnává texty se složením výstupů
po obnově značek. Použité jsou jen běhy, z nichž pochází výstup pro klíč
aktuálních požadavků. Zapisuje ji po auditu `mediparse-translation-provenance`
(`pixi run provenance-translation --workdir <pracovní adresář>`); generování z provenance ponechá
a odmítne zapsat, když originály, množina zpráv nebo české texty neodpovídají
pracovnímu adresáři překladu. Brána odmítne korpus s neprázdným `cs.parquet` a provenance
bez `translation` nebo bez `max_model_len` v provenance překladu. Přegenerování anglické provenance část `translation` nezachová,
takže po změně angličtiny je překlad zastaralý a brána to ohlásí. Provenance
překladu nenese commit specifikace.

### Obnova překladu

Příkazy spouští uživatel ve vlastním terminálu z kořene hlavního checkoutu.
Před novým překladem odložte starý pracovní adresář `build/translation`, aby se
nemíchaly běhy různých plánů.

```bash
pixi run --frozen snakemake --cores 2 build/smoketest/cohort.parquet
pixi run --frozen python translation/prepare.py --source build/smoketest/cohort.parquet --workdir build/translation --output-beyond-window
```

Na MetaCentru připravte úlohu pro kartu s 80 GB podle `translation/translate-job.sh`:
převezměte PBS požadavky a nastavení prostředí z `translation/job-env.sh`, pro
stažení vah použijte `download_weights "$repo/build/translation/requests.jsonl"`.
Syntetika běží bez shardování, proto vynechte požadavky na proměnné `SHARD` a
`SHARDS` i stejnojmenné argumenty překladu. V prostředí `translate` spustí úloha
z kořene repozitáře:

```bash
pixi run --frozen -e translate python translation/translate.py --workdir build/translation --batch 256 --fill continuous
```

Připravený skript úlohy předejte jako druhý argument `metacentrum-submit.sh`.
Po dokončení úlohy stáhněte výstupy a pokračujte sběrem:

```bash
pixi run --frozen bash scripts/metacentrum-submit.sh translation-synthetic <skript-úlohy> build/translation/requests.jsonl
pixi run --frozen bash scripts/metacentrum-fetch.sh translation-synthetic build/translation
pixi run --frozen python translation/collect.py --workdir build/translation --source build/smoketest/cohort.parquet --target resources/synthetic/cs.parquet
pixi run audit-corpus <discharge> <radiology> resources/synthetic/audit.json
pixi run --frozen provenance-translation --workdir build/translation
```

Sběr následuje až po dokončení úlohy a stažení jejích výstupů. Nový korpus,
audit a provenance se commitují společně.

## Změny specifikace

Specifikace se mění commitem. Korpus vzniklý podle starší verze se pozná podle
commitu specifikace v `provenance.json`; změna pravidel, která korpus nesplňuje,
znamená jeho přegenerování nebo opravu.
