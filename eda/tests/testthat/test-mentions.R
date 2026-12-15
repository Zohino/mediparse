MINIMAL_EXTRACTION_JSON <- '{
  "diagnoses": {"98": {"keywords_en": ["hypertension"], "acronyms_en": ["HTN"]}},
  "symptoms": {"R55": {"label_en": "Syncope and collapse", "keywords_en": ["syncope"], "acronyms_en": []}},
  "procedures": {"44": {"keywords_en": ["coronary artery bypass"], "acronyms_en": ["CABG"]}},
  "health_factors": {"smoking": {"label_cs": "Kouření", "icd9_prefixes": ["3051"], "icd10_prefixes": ["F172"], "keywords_en": ["former smoker"], "acronyms_en": []}},
  "drugs": {"heparin": {"names": ["heparin", "heparin sodium"], "keywords_en": ["heparin"], "acronyms_en": []}}
}'

test_that("read_extraction_terms načte platný minimální config", {
  path <- withr::local_tempfile(fileext = ".json")
  writeLines(MINIMAL_EXTRACTION_JSON, path)

  terms <- read_extraction_terms(path)

  expect_equal(terms$health_factors$smoking$label_cs, "Kouření")
  expect_equal(terms$health_factors$smoking$icd9_prefixes, "3051")
  expect_equal(terms$health_factors$smoking$icd10_prefixes, "F172")
  expect_equal(terms$drugs$heparin$names, c("heparin", "heparin sodium"))
  expect_equal(terms$symptoms$R55$label_en, "Syncope and collapse")
  expect_equal(terms$diagnoses[["98"]]$acronyms_en, "HTN")
  expect_equal(terms$symptoms$R55$acronyms_en, character())
})

test_that("read_extraction_terms odmítne neplatný config", {
  replacements <- list(
    c('["3051"]', '[]'),
    c('["F172"]', '[]'),
    c('"label_cs": "Kouření"', '"label_cs": ""'),
    c('"diagnoses":', '"extra": {}, "diagnoses":'),
    c('"keywords_en": ["hypertension"], ', ''),
    c('"acronyms_en": ["HTN"]', '"acronyms_en": ["HTN"], "extra": true'),
    c('"98": {', '"98": {"keywords_en": ["x"], "acronyms_en": []}, "98": {'),
    c('["heparin", "heparin sodium"]', '["heparin", "heparin"]'),
    c('["hypertension"]', '[]'),
    c('["hypertension"]', '[null]'),
    c('["hypertension"]', '"hypertension"'),
    c('["HTN"]', '{}'),
    c('["HTN"]', '[1]'),
    c('"Syncope and collapse"', '""'),
    c('["heparin", "heparin sodium"]', '[]'),
    c('"98": {', '"": {'),
    c('"diagnoses": {"98": {"keywords_en": ["hypertension"], "acronyms_en": ["HTN"]}}', '"diagnoses": []')
  )
  path <- withr::local_tempfile(fileext = ".json")
  for (replacement in replacements) {
    writeLines(sub(replacement[[1]], replacement[[2]], MINIMAL_EXTRACTION_JSON, fixed = TRUE), path)
    expect_error(read_extraction_terms(path), "Neplatný config extraction_terms.json", info = replacement[[2]])
  }
  writeLines('{', path)
  expect_error(read_extraction_terms(path), "Neplatný config extraction_terms.json")
})

test_that("read_candidates načte kapitolu, fráze a zkratky", {
  pool <- read_candidates(candidates_path())

  expect_equal(pool$diabetes$kapitola, "E")
  expect_equal(pool$diabetes$acronyms_en, c("DM", "DM2"))
  expect_equal(pool$pneumonia$acronyms_en, character())
  expect_true("afib" %in% pool$atrial_fibrillation$keywords_en)
})

test_that("každý kandidát má klíčová slova a kapitolu podle první předpony ICD-10", {
  pool <- read_candidates(candidates_path())

  for (entry in pool) {
    expect_true(length(entry$keywords_en) > 0L)
    expect_equal(entry$kapitola, substr(entry$icd10_prefixes[[1]], 1L, 1L))
  }
})

test_that("pool pokrývá právě SELECTION_SIZE kapitol", {
  pool <- read_candidates(candidates_path())

  expect_equal(length(unique(vapply(pool, function(entry) entry$kapitola, character(1)))), SELECTION_SIZE)
})

test_that("zkratky jsou velká písmena a číslice a fráze neobsahují zkratku velkými písmeny", {
  pool <- read_candidates(candidates_path())

  for (entry in pool) {
    expect_true(all(grepl("^[A-Z0-9]+$", entry$acronyms_en)))
    expect_equal(entry$keywords_en, tolower(entry$keywords_en))
  }
})

test_that("read_text_mentions načte negační výrazy a okno", {
  mentions <- read_text_mentions(text_mentions_path())

  expect_length(mentions$negation$cues, 11L)
  expect_equal(mentions$negation$window_chars, 40L)
  expect_true("denies" %in% mentions$negation$cues)
  expect_equal(names(mentions), "negation")
})

LONG <- strrep("x", SHORT_LIMIT)

CASES <- list(
  dm = list(
    label_cs = "Diabetes", icd9_prefixes = character(), icd10_prefixes = "E11",
    charlson = character(), kapitola = "E",
    keywords_en = c("diabetes", "diabetic"), acronyms_en = c("DM", "DM2")
  ),
  pn = list(
    label_cs = "Pneumonie", icd9_prefixes = character(), icd10_prefixes = "J18",
    charlson = character(), kapitola = "J",
    keywords_en = "pneumonia", acronyms_en = character()
  ),
  ami = list(
    label_cs = "Infarkt", icd9_prefixes = character(), icd10_prefixes = "I21",
    charlson = character(), kapitola = "I",
    keywords_en = "myocardial infarction", acronyms_en = c("MI", "CHF")
  ),
  af = list(
    label_cs = "Fibrilace", icd9_prefixes = character(), icd10_prefixes = "I48",
    charlson = character(), kapitola = "I",
    keywords_en = "atrial fibrillation", acronyms_en = c("AF", "HF")
  )
)

MENTIONS <- list(
  negation = list(cues = c("no", "denies", "family history", "not"), window_chars = 40L)
)

EMPTY_CODED <- "(SELECT NULL::VARCHAR AS note_id, NULL::VARCHAR AS kandidat WHERE false)"
SYMPTOM_ENTITIES <- lapply(c(fever = "fever", cough = "cough", chest_pain = "chest pain"), function(word) {
  list(keywords_en = word, acronyms_en = character())
})

test_that("re2_escape zneškodní speciální znaky a nerozbije pomlčku ani lomítko", {
  con <- mimic_con()
  specials <- strsplit(".+*?()[]{}|^$\\", "")[[1]]

  for (special in specials) {
    pattern <- paste0("x", re2_escape(special), "y")
    hit <- DBI::dbGetQuery(con, sprintf(
      "SELECT regexp_matches(%s, %s) AS a, regexp_matches('xzy', %s) AS b",
      DBI::dbQuoteString(con, paste0("x", special, "y")),
      DBI::dbQuoteString(con, pattern), DBI::dbQuoteString(con, pattern)
    ))
    expect_true(hit$a, info = special)
    expect_false(hit$b, info = special)
  }
  expect_equal(re2_escape(c("a-fib", "r/o")), c("a-fib", "r/o"))
})

test_that("mention_pattern bez zkratek nemá prázdnou alternativu a nechytá nesouvisející text", {
  con <- mimic_con()
  pattern <- mention_pattern("pneumonia", character())
  matched <- function(text) {
    DBI::dbGetQuery(con, sprintf(
      "SELECT regexp_matches(%s, %s) AS m", DBI::dbQuoteString(con, text),
      DBI::dbQuoteString(con, pattern)
    ))$m
  }

  expect_false(matched("nothing to see here"))
  expect_true(matched("Left PNEUMONIA noted"))
})

test_that("zkratky se hledají s rozlišením velikosti písmen a fráze bez něj", {
  texts <- c(
    "History of DM2 and CHF.", "mi casa, af, hf, dm", "Looking AFTER the MIXED case",
    "Diabetes today", "DIABETES today", "Prior MI noted", "Known AF, no HF."
  )
  con <- corpus_con(texts, c("E11", "J18", "I21", "Z99", "Z99", "Z99", "I48"))

  out <- mention_agreement(con, CASES, MENTIONS$negation, candidate_notes(con, CASES), "mention_flags_test")

  expect_equal(out$zminka[out$kandidat == "dm"], 3)
  expect_equal(out$zminka[out$kandidat == "ami"], 2)
  expect_equal(out$zminka[out$kandidat == "pn"], 0)
  expect_equal(out$zminka[out$kandidat == "af"], 1)
  expect_equal(out$icd_zminka[out$kandidat == "af"], 1)
})

test_that("mezera ve frázi se shoduje s libovolným bílým znakem včetně zalomení řádku", {
  texts <- c("Prior myocardial\ninfarction.", "Old myocardial  infarction.", "Myocardial infarction.")
  con <- corpus_con(texts)

  out <- mention_agreement(con, CASES, MENTIONS$negation, candidate_notes(con, CASES), "mention_flags_test")
  chest_con <- corpus_con("Has chest\npain today.")
  chest <- mention_agreement(chest_con, SYMPTOM_ENTITIES["chest_pain"], MENTIONS$negation, EMPTY_CODED, "mention_flags_test")

  expect_equal(out$zminka[out$kandidat == "ami"], 3)
  expect_equal(chest$zminka, 1)
})

test_that("zmínka až na konci velmi dlouhé zprávy se najde", {
  con <- corpus_con(paste0(strrep("lorem ipsum ", 1000), "pneumonia"), "J18")

  out <- mention_agreement(con, CASES, MENTIONS$negation, candidate_notes(con, CASES), "mention_flags_test")

  expect_gt(DBI::dbGetQuery(con, "SELECT max(length(text)) AS n FROM discharge")$n, 10000)
  expect_equal(out$zminka[out$kandidat == "pn"], 1)
  expect_equal(out$icd_zminka[out$kandidat == "pn"], 1)
})

test_that("negovaná zmínka je zmínka bez tvrzení a kladná zmínka vedle ní tvrzení dá", {
  con <- corpus_con(c(
    "No pneumonia.", "No pneumonia on CXR; treated for pneumonia.", "Pneumonia on CXR."
  ))

  out <- mention_agreement(con, CASES, MENTIONS$negation, candidate_notes(con, CASES), "mention_flags_test")
  row <- out[out$kandidat == "pn", ]

  expect_equal(row$zminka, 3)
  expect_equal(row$tvrzeni, 2)
})

test_that("negace pokrývá výčet v okně, ale ne tečku ani víc než 40 znaků", {
  filler <- strrep("word ", 12)
  texts <- c(
    "Patient denies fever, chills or cough.",
    "Denies chills. Fever overnight.",
    paste0("No ", filler, "fever"),
    "Family history of diabetes."
  )
  con <- corpus_con(texts)

  symptoms <- mention_agreement(con, SYMPTOM_ENTITIES, MENTIONS$negation, EMPTY_CODED, "mention_flags_symptoms")
  fever <- symptoms[symptoms$kandidat == "fever", ]
  cough <- symptoms[symptoms$kandidat == "cough", ]
  diabetes <- mention_agreement(con, CASES, MENTIONS$negation, candidate_notes(con, CASES), "mention_flags_test")
  diabetes <- diabetes[diabetes$kandidat == "dm", ]

  expect_equal(c(cough$zminka, cough$tvrzeni), c(1, 0))
  expect_equal(c(fever$zminka, fever$tvrzeni), c(3, 2))
  expect_equal(c(diabetes$zminka, diabetes$tvrzeni), c(1, 0))
})

test_that("do populace patří jen zprávy vstupního korpusu a icd se rovná prevalenci", {
  notes <- data.frame(
    note_id = c("n1", "n2", "n3", "n4", "n5"),
    subject_id = c("s1", "s2", "s3", "s4", "s5"),
    hadm_id = c("h1", "h2", "h3", "h4", "h5"),
    text = c(
      paste0("Pneumonia seen. ", LONG), paste0("Pneumonia elsewhere. ", LONG), "Pneumonia",
      paste0("Pneumonia seen. ", LONG), paste0("Pneumonia, no code. ", LONG)
    ),
    stringsAsFactors = FALSE
  )
  codes <- data.frame(
    hadm_id = c("h1", "h2", "h3", "h4"), icd_code = c("J18", "Z99", "J18", "J18"),
    icd_version = "10", stringsAsFactors = FALSE
  )
  con <- mimic_con(discharge = notes, diagnoses_icd = codes)

  out <- mention_agreement(con, CASES, MENTIONS$negation, candidate_notes(con, CASES), "mention_flags_test")
  row <- out[out$kandidat == "pn", ]
  prevalence <- candidate_prevalence(con, CASES)

  expect_equal(c(row$celkem, row$zminka, row$icd_zminka), c(2, 2, 1))
  expect_equal(row$icd, prevalence$n[prevalence$kandidat == "pn"])
  expect_equal(row$icd, 1)
})

test_that("zpráva se zmínkou bez kódu kandidáta zvedne zminka, ale ne icd_zminka", {
  con <- corpus_con(c("Diabetes noted.", "Diabetes noted twice.", "Other."), c("E11", "Z99", "E11"))

  row <- mention_agreement(con, CASES, MENTIONS$negation, candidate_notes(con, CASES), "mention_flags_test")
  row <- row[row$kandidat == "dm", ]

  expect_equal(c(row$icd, row$zminka, row$icd_zminka, row$celkem), c(2, 2, 1, 3))
})

test_that("počty tvrzení kandidáta se dělí na zprávy s kódem a bez něj", {
  con <- corpus_con(c("No diabetes.", "Diabetes.", "Diabetes DM2."), c("E11", "E11", "Z99"))

  row <- mention_agreement(con, CASES, MENTIONS$negation, candidate_notes(con, CASES), "mention_flags_test")
  row <- row[row$kandidat == "dm", ]

  expect_equal(
    c(row$zminka, row$tvrzeni, row$icd_zminka, row$icd_tvrzeni), c(3, 2, 2, 1)
  )
})

test_that("obecné měření spočítá zmínky a tvrzení i bez kódů", {
  texts <- c("Fever and cough.", "No fever.", "Denies fever, cough.", "Nothing.")
  con <- corpus_con(texts)

  out <- mention_agreement(con, SYMPTOM_ENTITIES, MENTIONS$negation, EMPTY_CODED, "mention_flags_symptoms")

  expect_equal(out$kandidat, names(SYMPTOM_ENTITIES))
  expect_equal(out$zminka[out$kandidat == "fever"], 3)
  expect_equal(out$tvrzeni[out$kandidat == "fever"], 1)
  expect_equal(out$zminka[out$kandidat == "chest_pain"], 0)
  expect_equal(unique(out$celkem), 4)
})

test_that("mention_flags nahradí tabulku při změně entity se stejným jménem", {
  con <- corpus_con(c("Diabetes.", "No pneumonia.", "Pneumonia again."))
  first <- mention_agreement(con, CASES["dm"], MENTIONS$negation, EMPTY_CODED, "mention_flags_test")
  second <- mention_agreement(con, CASES["pn"], MENTIONS$negation, EMPTY_CODED, "mention_flags_test")

  expect_equal(c(first$zminka, first$tvrzeni), c(1, 1))
  expect_equal(second$kandidat, "pn")
  expect_equal(c(second$zminka, second$tvrzeni), c(2, 1))
})

test_that("prázdný korpus vrátí nuly a nespadne", {
  con <- mimic_con()

  agreement <- mention_agreement(con, CASES, MENTIONS$negation, candidate_notes(con, CASES), "mention_flags_test")

  expect_equal(nrow(agreement), 4L)
  expect_equal(unique(c(agreement$icd, agreement$zminka, agreement$celkem)), 0)
})

agreement_row <- function(...) {
  base <- list(
    kandidat = "dm", icd = 100, zminka = 140, tvrzeni = 100, icd_zminka = 80,
    icd_tvrzeni = 60, celkem = 400
  )
  as.data.frame(modifyList(base, list(...)), stringsAsFactors = FALSE)
}

RUBRIC_POOL <- list(
  dm = list(label_cs = "Diabetes", kapitola = "E"),
  hf = list(label_cs = "Srdeční selhání", kapitola = "I"),
  af = list(label_cs = "Fibrilace", kapitola = "I"),
  copd = list(label_cs = "CHOPN", kapitola = "J"),
  pn = list(label_cs = "Pneumonie", kapitola = "J"),
  ckd = list(label_cs = "CKD", kapitola = "N"),
  sepsis = list(label_cs = "Sepse", kapitola = "A")
)

rubric_inputs <- function(share = c(dm = 0.7, hf = 0.6, af = 0.9, copd = 0.55, pn = 0.8, ckd = 0.5, sepsis = 0.4),
                          prevalence = c(dm = 0.3, hf = 0.2, af = 0.2, copd = 0.2, pn = 0.2, ckd = 0.2, sepsis = 0.1)) {
  keys <- names(RUBRIC_POOL)
  list(
    prevalence = data.frame(
      kandidat = keys, n = unname(prevalence[keys]) * 1000, celkem = 1000,
      stringsAsFactors = FALSE
    ),
    agreement = data.frame(
      kandidat = keys, icd = 200, zminka = 100, tvrzeni = 90,
      icd_zminka = unname(share[keys]) * 200, icd_tvrzeni = 50, celkem = 1000,
      stringsAsFactors = FALSE
    )
  )
}

run_rubric <- function(inputs) {
  rubric(inputs$prevalence, inputs$agreement, RUBRIC_POOL)
}

test_that("rubrika dá výsledek podle pásma a prahu shody a drží pořadí configu", {
  out <- run_rubric(rubric_inputs())

  expect_equal(out$kandidat, names(RUBRIC_POOL))
  expect_equal(out$kapitola, c("E", "I", "I", "J", "J", "N", "A"))
  expect_equal(out$shoda, c(0.7, 0.6, 0.9, 0.55, 0.8, 0.5, 0.4))
  expect_equal(out$pasmo, rep("v", 7L))
  expect_equal(out$verdikt_shody, c(rep("splňuje", 6L), "nesplňuje"))
  expect_equal(
    out$vysledek,
    c("prošel", "prošel", "prošel", "prošel", "prošel", "prošel", "neprošel")
  )
})

test_that("práh shody 0,5 a hranice pásma projdou včetně", {
  inputs <- rubric_inputs(
    share = c(dm = 0.5, hf = 0.5, af = 0.5, copd = 0.5, pn = 0.5, ckd = 0.49, sepsis = 0.5),
    prevalence = c(dm = 0.05, hf = 0.6, af = 0.049, copd = 0.601, pn = 0.2, ckd = 0.2, sepsis = 0.2)
  )

  out <- run_rubric(inputs)

  expect_equal(out$pasmo[1:5], c("v", "v", "pod", "nad", "v"))
  expect_equal(
    out$vysledek,
    c("prošel", "prošel", "neprošel", "neprošel", "prošel", "neprošel", "prošel")
  )
})

test_that("kandidát bez ICD má nedefinovanou shodu a nelze jej posoudit", {
  inputs <- rubric_inputs()
  inputs$agreement$icd[2] <- 0
  inputs$agreement$icd_zminka[2] <- 0

  out <- run_rubric(inputs)

  expect_true(is.na(out$shoda[2]))
  expect_equal(out$vysledek[2], "nelze")
  expect_equal(out$verdikt_shody[2], "nelze")
  table <- rubric_table(out, select_five(out), RUBRIC_POOL)
  expect_equal(table$shoda[2], "–")
  expect_equal(table$vysledek[2], "nelze posoudit")
})

SHARES <- function(...) {
  base <- c(dm = 0.7, hf = 0.6, af = 0.9, copd = 0.55, pn = 0.8, ckd = 0.5, sepsis = 0.9)
  replace(base, names(list(...)), unlist(list(...)))
}

test_that("nedefinovaná shoda dá nelze posoudit i u kandidáta mimo pásmo", {
  inputs <- rubric_inputs(prevalence = c(
    dm = 0.01, hf = 0.2, af = 0.9, copd = 0.2, pn = 0.2, ckd = 0.2, sepsis = 0.1
  ))
  inputs$agreement[1:3, c("icd", "icd_zminka")] <- 0

  out <- run_rubric(inputs)

  expect_equal(out$pasmo[1:3], c("pod", "v", "nad"))
  expect_equal(out$vysledek[1:3], rep("nelze", 3L))
})

test_that("všechny nedefinované shody dají kind nelze i při viditelné prevalenci mimo pásmo", {
  inputs <- rubric_inputs(prevalence = c(
    dm = 0.01, hf = 0.01, af = 0.01, copd = 0.9, pn = 0.9, ckd = 0.9, sepsis = 0.9
  ))
  inputs$agreement[c("icd", "icd_zminka")] <- 0

  expect_equal(select_five(run_rubric(inputs))$kind, "nelze")
})

test_that("select_five vybere z každé kapitoly kandidáta s nejvyšší shodou", {
  out <- select_five(run_rubric(rubric_inputs(share = SHARES())))

  expect_equal(out$kind, "vyber")
  expect_equal(out$selected, c("dm", "af", "pn", "ckd", "sepsis"))
  expect_equal(out$filled, character())
  expect_equal(out$passed, names(RUBRIC_POOL))
  expect_equal(out$failed, character())
  expect_equal(out$unknown, character())
})

test_that("při shodě rozhoduje pořadí v configu", {
  inputs <- rubric_inputs(share = SHARES(hf = 0.8, af = 0.8, copd = 0.55, pn = 0.55, ckd = 0.6))

  out <- select_five(run_rubric(inputs))

  expect_equal(out$selected, c("dm", "hf", "copd", "ckd", "sepsis"))
})

test_that("prázdnou kapitolu doplní nejlepší zbývající prošlý kandidát", {
  inputs <- rubric_inputs(share = SHARES(copd = 0.3, pn = 0.2, ckd = 0.6))

  out <- select_five(run_rubric(inputs))

  expect_equal(out$selected, c("dm", "hf", "af", "ckd", "sepsis"))
  expect_equal(out$filled, "hf")
  expect_equal(out$failed, c("copd", "pn"))
})

test_that("méně než pět prošlých znamená, že se vyberou všichni prošlí", {
  inputs <- rubric_inputs(share = SHARES(copd = 0.3, pn = 0.2, ckd = 0.1))

  out <- select_five(run_rubric(inputs))

  expect_equal(out$passed, c("dm", "hf", "af", "sepsis"))
  expect_equal(out$selected, out$passed)
  expect_lt(length(out$selected), SELECTION_SIZE)
})

test_that("když nikdo neprojde, výběr je prázdný a typ zůstává vyber", {
  inputs <- rubric_inputs(share = SHARES(
    dm = 0.1, hf = 0.1, af = 0.1, copd = 0.1, pn = 0.1, ckd = 0.1, sepsis = 0.1
  ))

  out <- select_five(run_rubric(inputs))

  expect_equal(out$kind, "vyber")
  expect_equal(out$selected, character())
  expect_equal(out$failed, names(RUBRIC_POOL))
})

test_that("chybějící hodnoty a prázdný korpus dají nelze", {
  inputs <- rubric_inputs()
  inputs$agreement[c("icd", "icd_zminka")] <- 0
  inputs$prevalence$n <- NA_real_
  empty <- list(prevalence = inputs$prevalence[0, ], agreement = inputs$agreement[0, ])

  expect_equal(select_five(run_rubric(inputs))$kind, "nelze")
  expect_equal(select_five(run_rubric(empty))$kind, "nelze")
})

test_that("select_five odmítne pool s víc kapitolami, než kolik má pětice míst", {
  ranked <- data.frame(
    kandidat = letters[1:6], kapitola = LETTERS[1:6], podil = 0.2, pasmo = "v",
    shoda = 0.8, verdikt_shody = "splňuje", vysledek = "prošel", stringsAsFactors = FALSE
  )

  expect_error(select_five(ranked), "kapitol")
})

test_that("rubric_table označí vybrané, doplněné, neprošlé a nelze posoudit", {
  inputs <- rubric_inputs(share = SHARES(copd = 0.3, pn = 0.2, ckd = 0.6))
  inputs$agreement[7, c("icd", "icd_zminka")] <- 0
  ranked <- run_rubric(inputs)

  out <- rubric_table(ranked, select_five(ranked), RUBRIC_POOL)

  expect_equal(out$kandidat[1:2], c("Diabetes", "Srdeční selhání"))
  expect_equal(
    out$vysledek,
    c("vybrán", "vybrán doplněním", "vybrán", "neprošel", "neprošel", "vybrán", "nelze posoudit")
  )
})

test_that("rubric_table označí prošlého kandidáta, který výběr nepojal", {
  ranked <- run_rubric(rubric_inputs(share = SHARES()))

  out <- rubric_table(ranked, select_five(ranked), RUBRIC_POOL)

  expect_equal(
    out$vysledek,
    c("vybrán", "prošel", "vybrán", "prošel", "vybrán", "vybrán", "vybrán")
  )
})

test_that("agreement_table zveřejní počty a čtyři podíly přesně", {
  agreement <- agreement_row(
    icd = 50, zminka = 40, tvrzeni = 30, icd_zminka = 9, icd_tvrzeni = 6, celkem = 200
  )

  out <- agreement_table(agreement, "Diabetes")

  expect_equal(out$icd, "50")
  expect_equal(out$p_zminka_icd, "18,0")
  expect_equal(out$p_tvrzeni_icd, "12,0")
  expect_equal(out$zminka, "40")
  expect_equal(out$icd_zminka, "9")
  expect_equal(out$p_icd_zminka, "22,5")
  expect_equal(out$p_icd_tvrzeni, "20,0")
})

test_that("agreement_points vrátí i malé počty kandidáta ve dvou metrikách", {
  agreement <- agreement_row(icd = 5, icd_zminka = 4, icd_tvrzeni = 3)

  out <- agreement_points(agreement, CASES)

  expect_equal(nrow(out), 2L)
  expect_equal(as.character(out$kandidat), c("Diabetes", "Diabetes"))
  expect_equal(out$podil, c(0.8, 0.6))
  expect_equal(nrow(agreement_points(agreement[0, ], CASES)), 0L)
})

test_that("agreement_points vynechá nedefinované podíly a zachová všechny úrovně kandidátů", {
  agreement <- rbind(
    agreement_row(kandidat = "dm", icd = 5, icd_zminka = 4, icd_tvrzeni = 3),
    agreement_row(kandidat = "pn", icd = 0, icd_zminka = 0, icd_tvrzeni = 0)
  )

  out <- agreement_points(agreement, CASES)

  expect_equal(nrow(out), 2L)
  expect_equal(as.character(out$kandidat), c("Diabetes", "Diabetes"))
  expect_equal(out$podil, c(0.8, 0.6))
  expect_true(all(is.finite(out$podil)))
  expect_equal(levels(out$kandidat), c("Fibrilace", "Infarkt", "Pneumonie", "Diabetes"))
})


test_that("selection_text popíše výběr, doplnění, neúplnost i větev nelze", {
  pool <- list(
    dm = list(label_cs = "Diabetes"), hf = list(label_cs = "Srdeční selhání"),
    af = list(label_cs = "Fibrilace")
  )
  complete <- list(
    kind = "vyber", selected = c("dm", "hf"), filled = "hf", passed = c("dm", "hf"),
    failed = "af", unknown = character()
  )

  expect_match(selection_text(complete, pool), "vybrala 2 diagnózy: Diabetes (`dm`) a Srdeční selhání (`hf`)", fixed = TRUE)
  expect_match(selection_text(complete, pool), "Pětice není úplná", fixed = TRUE)
  expect_match(selection_text(complete, pool), "Doplněním prázdných kapitol vznikla část výběru: Srdeční selhání (`hf`)", fixed = TRUE)
  expect_match(selection_text(modifyList(complete, list(selected = "dm", filled = character())), pool), "vybrala 1 diagnózu", fixed = TRUE)
  expect_match(selection_text(modifyList(complete, list(selected = character(), filled = character())), pool), "Žádný kandidát", fixed = TRUE)
  expect_match(selection_text(list(kind = "nelze"), pool), "nelze posoudit", fixed = TRUE)
})

test_that("noise_text skloňuje počet kandidátů s nízkým P(ICD+ | zmínka) a ošetří nulový jmenovatel", {
  low <- function(key) {
    agreement_row(kandidat = key, zminka = 300, icd_zminka = 80, tvrzeni = 250, icd_tvrzeni = 60)
  }
  one <- rbind(low("dm"), agreement_row(kandidat = "pn"))
  two <- rbind(low("dm"), low("pn"), agreement_row(kandidat = "ami"))
  empty <- agreement_row(kandidat = "ami", zminka = 0, icd_zminka = 0)
  tail <- paste(
    "U diagnóz s nízkou hodnotou nemusí být zpráva bez kódu, ale se zmínkou, opravdu negativní."
  )

  expect_equal(
    noise_text(one, CASES),
    paste("Riziko šumu v negativní třídě se týká 1\u00a0kandidáta s P(ICD+ | zmínka) pod 50\u00a0%: Diabetes.", tail)
  )
  expect_equal(
    noise_text(two, CASES),
    paste("Riziko šumu v negativní třídě se týká 2\u00a0kandidátů s P(ICD+ | zmínka) pod 50\u00a0%: Diabetes a Pneumonie.", tail)
  )
  expect_match(noise_text(agreement_row(kandidat = "pn"), CASES), "Žádný kandidát", fixed = TRUE)
  expect_match(noise_text(empty, CASES), "nelze posoudit", fixed = TRUE)
})

PARAMETER_POOL <- list(
  dm = list(keywords_en = c("diabetes", "diabetic"), acronyms_en = c("DM", "DM2")),
  hf = list(keywords_en = "heart failure", acronyms_en = character()),
  pn = list(keywords_en = "pneumonia", acronyms_en = "PNA"),
  af = list(keywords_en = "atrial fibrillation", acronyms_en = "AF")
)

parameter_inputs <- function(selected = c("pn", "dm")) {
  keys <- names(PARAMETER_POOL)
  grid <- expand.grid(radek = keys, sloupec = keys, stringsAsFactors = FALSE)
  grid <- grid[grid$radek != grid$sloupec, ]
  grid$n_i <- c(dm = 200, hf = 100, pn = 80, af = 50)[grid$radek]
  grid$n_j <- c(dm = 200, hf = 100, pn = 80, af = 50)[grid$sloupec]
  grid$n_ij <- 20
  grid$podil <- grid$n_ij / grid$n_i
  list(
    selection = list(kind = "vyber", selected = selected),
    prevalence = data.frame(
      kandidat = keys, n = c(200, 100, 80, 50), celkem = 1000, stringsAsFactors = FALSE
    ),
    agreement = data.frame(
      kandidat = keys, icd = c(200, 100, 80, 50), zminka = c(300, 120, 90, 60),
      icd_zminka = c(150, 90, 40, 45), celkem = 1000, stringsAsFactors = FALSE
    ),
    cells = grid
  )
}

run_parameters <- function(inputs) {
  synthetic_parameters(
    inputs$selection, inputs$prevalence, inputs$agreement, inputs$cells, PARAMETER_POOL
  )
}

test_that("synthetic_parameters řadí podle poolu, ne podle výběru, a zaokrouhluje na 4 místa", {
  out <- run_parameters(parameter_inputs(c("pn", "dm")))

  expect_equal(as.character(out$selection), c("dm", "pn"))
  expect_equal(names(out$prevalence), c("dm", "pn"))
  expect_equal(unlist(out$prevalence), c(dm = 0.2, pn = 0.08))
  expect_equal(names(out$mentions), c("dm", "pn"))
  expect_equal(names(out$conditional), c("dm", "pn"))
})

test_that("míry zmínek jsou icd_zminka / icd a (zminka - icd_zminka) / (celkem - icd)", {
  out <- run_parameters(parameter_inputs(c("dm", "pn")))

  expect_equal(out$mentions$dm$given_positive, 0.75)
  expect_equal(out$mentions$dm$given_negative, round(150 / 800, 4))
  expect_equal(out$mentions$pn$given_positive, 0.5)
  expect_equal(out$mentions$pn$given_negative, round(50 / 920, 4))
  expect_equal(out$mentions$pn$given_negative, 0.0543)
})

test_that("matice má diagonálu 1 a mimo ni n_ij / n_i zaokrouhlené na 4 místa", {
  inputs <- parameter_inputs(c("dm", "pn"))
  inputs$cells$n_ij[inputs$cells$radek == "pn" & inputs$cells$sloupec == "dm"] <- 7
  inputs$cells$podil <- inputs$cells$n_ij / inputs$cells$n_i

  out <- run_parameters(inputs)

  expect_equal(out$conditional$dm$dm, 1)
  expect_equal(out$conditional$pn$pn, 1)
  expect_equal(out$conditional$dm$pn, 0.1)
  expect_equal(out$conditional$pn$dm, 0.0875)
  expect_equal(names(out$conditional$dm), c("dm", "pn"))
})

test_that("klíčová slova jsou fráze a pak zkratky a kandidát bez zkratek nese jen fráze", {
  out <- run_parameters(parameter_inputs(c("dm", "hf")))

  expect_equal(as.character(out$mentions$dm$keywords), c("diabetes", "diabetic", "DM", "DM2"))
  expect_equal(as.character(out$mentions$hf$keywords), "heart failure")
})

test_that("nulové jmenovatele měr zmínek projdou do parametrů jako NA", {
  inputs <- parameter_inputs(c("dm", "pn"))
  inputs$agreement[inputs$agreement$kandidat == "dm", c("icd", "icd_zminka")] <- 0
  inputs$agreement$celkem[inputs$agreement$kandidat == "pn"] <- 80

  out <- run_parameters(inputs)

  expect_true(is.na(out$mentions$dm$given_positive))
  expect_true(is.na(out$mentions$pn$given_negative))
  expect_equal(out$mentions$dm$given_negative, 0.3)
  expect_equal(out$mentions$pn$given_positive, 0.5)
})

test_that("výběr nelze a prázdný výběr dají prázdné objekty", {
  inputs <- parameter_inputs()

  for (selection in list(list(kind = "nelze"), list(kind = "vyber", selected = character()))) {
    inputs$selection <- selection
    out <- run_parameters(inputs)

    expect_length(out$selection, 0L)
    expect_equal(names(out), c("selection", "prevalence", "conditional", "mentions"))
    for (name in c("prevalence", "conditional", "mentions")) {
      expect_length(out[[name]], 0L)
      expect_false(is.null(names(out[[name]])))
    }
  }
})

extraction_records <- function() unlist(read_extraction_terms(extraction_terms_path()), recursive = FALSE)

extraction_prefix_match <- function(codes, prefixes) {
  grepl(sprintf("^(%s)", paste(prefixes, collapse = "|")), codes)
}

extraction_pool_match <- function(codes, version) {
  pool <- read_candidates(candidates_path())
  field <- if (version == 9L) "icd9_prefixes" else "icd10_prefixes"
  prefixes <- unlist(lapply(pool, `[[`, field), use.names = FALSE)
  extraction_prefix_match(codes, prefixes)
}

test_that("read_extraction_terms načte pět tříd a jejich počty", {
  terms <- read_extraction_terms(extraction_terms_path())

  expect_named(terms, c("diagnoses", "symptoms", "procedures", "health_factors", "drugs"))
  expect_length(terms$diagnoses, 121L)
  expect_length(terms$symptoms, 28L)
  expect_length(terms$procedures, 36L)
  expect_length(terms$health_factors, 16L)
  drug_names <- unlist(lapply(terms$drugs, `[[`, "names"), use.names = FALSE)
  expect_length(unique(drug_names), 270L)
  expect_equal(anyDuplicated(drug_names), 0L)
  expect_true(all(c("98", "163", "151") %in% names(terms$diagnoses)))
  expect_true("R57" %in% names(terms$symptoms))
  expect_true(all(c("216", "54") %in% names(terms$procedures)))
})

test_that("léky slučují názvy jedné látky a oddělují kombinace a soli", {
  drugs <- read_extraction_terms(extraction_terms_path())$drugs
  drug_names <- lapply(drugs, `[[`, "names")
  owners <- stats::setNames(rep(names(drugs), lengths(drug_names)), unlist(drug_names, use.names = FALSE))
  same <- list(
    c("heparin", "heparin sodium"),
    c("metoprolol tartrate", "metoprolol succinate xl"),
    c("potassium chloride", "potassium chloride (powder)"),
    c("phosphorus", "neutra-phos"),
    c("influenza vaccine quadrivalent", "influenza virus vaccine"),
    c("multivitamins", "multivitamins w/minerals")
  )
  different <- list(
    c("oxycodone (immediate release)", "oxycodone-acetaminophen"),
    c("magnesium sulfate", "magnesium oxide", "magnesium citrate", "milk of magnesia"),
    c("calcium carbonate", "calcium gluconate", "calcium acetate"),
    c("potassium chloride", "potassium phosphate"),
    c("sodium bicarbonate", "sodium phosphate", "sodium polystyrene sulfonate"),
    c("ferrous sulfate", "ferric gluconate")
  )
  expect_false(anyNA(owners[unlist(c(same, different), use.names = FALSE)]))
  for (group in same) expect_length(unique(owners[group]), 1L)
  for (group in different) expect_length(unique(owners[group]), length(group))
})

test_that("diagnózy splňují vyřazovací pravidla nad mapami CCS", {
  keys <- names(read_extraction_terms(extraction_terms_path())$diagnoses)
  ccs <- read_ccs("diagnoses")
  labels <- ccs$labels$nazev[match(keys, ccs$labels$kategorie)]
  expect_false(anyNA(labels))
  expect_false(any(grepl("^E Codes", labels)))
  expect_false("259" %in% keys)
  gems <- utils::read.table(project_path("resources", "icd", "2018_I9gem.txt"), colClasses = "character")
  symptom9 <- gems$V1[startsWith(gems$V2, "R")]
  map <- ccs$map
  symptom <- (map$version == 9L & map$code %in% symptom9) |
    (map$version == 10L & startsWith(map$code, "R"))
  map <- map[!symptom & map$kategorie %in% keys, ]
  for (key in keys) {
    rows <- map[map$kategorie == key, ]
    expect_gt(nrow(rows), 0L, label = key)
    shares <- vapply(unique(rows$version), function(version) {
      mean(extraction_pool_match(rows$code[rows$version == version], version))
    }, numeric(1))
    expect_true(all(shares < 0.5), info = key)
    administrative <- ifelse(rows$version == 9L, grepl("^[VE]", rows$code), grepl("^[V-Z]", rows$code))
    expect_lt(mean(administrative), 0.5, label = key)
  }
})

test_that("symptomy splňují vyřazovací pravidla", {
  keys <- names(read_extraction_terms(extraction_terms_path())$symptoms)
  expect_true(all(grepl("^R[0-6][0-9]$", keys)))
  map <- read_ccs("diagnoses")$map
  for (key in keys) {
    codes <- map$code[map$version == 10L & startsWith(map$code, key)]
    expect_gt(length(codes), 0L, label = key)
    expect_lt(mean(extraction_pool_match(codes, 10L)), 0.5, label = key)
  }
})

test_that("výkony splňují vyřazovací pravidla", {
  keys <- names(read_extraction_terms(extraction_terms_path())$procedures)
  labels <- read_ccs("procedures")$labels
  titles <- labels$nazev[match(keys, labels$kategorie)]
  expect_false(anyNA(titles))
})

test_that("výrazy jsou jedinečné napříč třídami a poolem", {
  fields <- c("keywords_en", "acronyms_en")
  terms <- unlist(lapply(extraction_records(), `[`, fields), use.names = FALSE)
  pool <- jsonlite::read_json(candidates_path())$candidates
  pool_terms <- lapply(pool, function(entry) {
    unique(tolower(unlist(entry[c(fields, "variants_en")], use.names = FALSE)))
  })
  all_terms <- c(tolower(terms), unlist(pool_terms, use.names = FALSE))
  expect_equal(all_terms[duplicated(all_terms)], "chemotherapy")
})

test_that("výrazy mají tvar fráze a zkratky", {
  records <- extraction_records()
  keywords <- unlist(lapply(records, `[[`, "keywords_en"), use.names = FALSE)
  acronyms <- unlist(lapply(records, `[[`, "acronyms_en"), use.names = FALSE)
  expect_equal(keywords, tolower(keywords))
  expect_equal(keywords, gsub("[[:space:]]+", " ", trimws(keywords)))
  expect_false(any(grepl("\\s", acronyms)))
  expect_true(all(grepl("[A-Z]", acronyms)))
  expect_true(all(grepl("^[[:alnum:]](.*[[:alnum:]])?$", c(keywords, acronyms))))
  analytes <- c(
    "albumin", "glucose", "dextrose", "sodium", "potassium", "chloride", "bicarbonate",
    "magnesium", "calcium", "phosphate", "phosphorus", "iron", "vitamin b12", "b12",
    "folate", "vitamin d"
  )
  expect_length(intersect(keywords, analytes), 0L)
})

test_that("read_text_mentions odmítne neplatný tvar", {
  path <- withr::local_tempfile(fileext = ".json")
  for (raw in c('{"negation":{"cues":["no"],"window_chars":40},"symptoms":{}}',
                '{"negation":{"cues":["no"]}}',
                '{"negation":{"cues":["no"],"window_chars":"40"}}',
                '{"negation":{"cues":["no"],"window_chars":40.5}}',
                '{"negation":{"cues":["no"],"window_chars":-1}}',
                '{"negation":{"cues":["no"],"window_chars":[40,41]}}',
                '{"negation":{"cues":[1],"window_chars":40}}')) {
    writeLines(raw, path)
    expect_error(read_text_mentions(path), "Neplatný config text_mentions.json")
  }
})

test_that("mention_agreement počítá čtyři počty nad libovolnou relací kódů", {
  con <- corpus_con(c("Foo here.", "No foo.", "Foo again.", "Nothing."))
  entities <- list(x = list(keywords_en = "foo", acronyms_en = character()))
  coded <- "(SELECT * FROM (VALUES ('n1', 'x'), ('n2', 'x'), ('n4', 'x'), ('n9', 'x')) t(note_id, kandidat))"
  out <- mention_agreement(con, entities, MENTIONS$negation, coded, "mention_flags_test")
  expect_equal(out, data.frame(kandidat = "x", icd = 3, zminka = 3, tvrzeni = 2,
    icd_zminka = 2, icd_tvrzeni = 1, celkem = 4))
})

test_that("mention_agreement vystačí s malou pamětí i při velkých relacích kódů", {
  con <- corpus_con(rep("Foo here.", 4000))
  entities <- stats::setNames(
    rep(list(list(keywords_en = "foo", acronyms_en = character())), 32), paste0("x", 1:32)
  )
  DBI::dbWriteTable(con, "memory_entity_keys", data.frame(kandidat = names(entities)), temporary = TRUE)
  coded <- "(SELECT note_id, kandidat FROM discharge CROSS JOIN memory_entity_keys)"
  DBI::dbExecute(con, "SET threads = 1")
  DBI::dbExecute(con, "SET temp_directory = ''")
  DBI::dbExecute(con, "SET memory_limit = '64MB'")

  out <- mention_agreement(con, entities, MENTIONS$negation, coded, "mention_flags_memory")

  expect_equal(out, data.frame(kandidat = names(entities), icd = 4000, zminka = 4000,
    tvrzeni = 4000, icd_zminka = 4000, icd_tvrzeni = 4000, celkem = 4000))
})

test_that("mention_flags zachová výrazy a pořadí sloupců přes hranici dávky", {
  keys <- sprintf("term%03d", seq_len(MENTION_BATCH + 1L))
  entities <- stats::setNames(lapply(keys, function(key) {
    list(keywords_en = key, acronyms_en = character())
  }), keys)
  con <- corpus_con(c(paste0(keys[MENTION_BATCH], "."), paste("No", keys[MENTION_BATCH + 1L]), "Nothing."))

  table <- mention_flags(con, entities, MENTIONS$negation, "mention_flags_boundary")
  out <- DBI::dbGetQuery(con, sprintf("SELECT * FROM %s ORDER BY note_id", table))

  columns <- sprintf("e%03d", seq_along(entities))
  expect_named(out, c("note_id", paste0(columns, "_m"), paste0(columns, "_t")))
  expect_equal(out$note_id, c("n1", "n2", "n3"))
  expected <- matrix(FALSE, nrow = 3, ncol = length(entities))
  expected[1, MENTION_BATCH] <- TRUE
  expected[2, MENTION_BATCH + 1L] <- TRUE
  expect_equal(unname(as.matrix(out[paste0(columns, "_m")])), expected)
  expected[2, MENTION_BATCH + 1L] <- FALSE
  expect_equal(unname(as.matrix(out[paste0(columns, "_t")])), expected)
  expect_false(any(startsWith(DBI::dbListTables(con), "mention_flags_boundary_b")))
})

test_that("kódy faktorů jsou v mapách CCS a páry odpovídají GEMs", {
  factors <- read_extraction_terms(extraction_terms_path())$health_factors
  pool <- read_candidates(candidates_path())
  map <- read_ccs("diagnoses")$map
  gems <- lapply(c("9", "10"), function(version) {
    utils::read.table(project_path("resources", "icd", paste0("2018_I", version, "gem.txt")), colClasses = "character")
  })
  names(gems) <- c("9", "10")
  unmatched <- character()
  for (version in c(9L, 10L)) {
    field <- paste0("icd", version, "_prefixes")
    target_field <- if (version == 9L) "icd10_prefixes" else "icd9_prefixes"
    gem <- gems[[as.character(version)]]
    for (entry in factors) {
      prefixes <- entry[[field]]
      for (prefix in prefixes) {
        expect_true(any(map$version == version & startsWith(map$code, prefix)), info = prefix)
      }
      rows <- gem[extraction_prefix_match(gem$V1, prefixes), ]
      matches <- extraction_prefix_match(rows$V2, entry[[target_field]])
      if (version == 9L) {
        expect_true(all(matches), info = paste(rows$V1[!matches], collapse = ", "))
      } else {
        unmatched <- c(unmatched, rows$V1[!matches])
      }
    }
    prefixes <- unlist(lapply(factors, `[[`, field), use.names = FALSE)
    codes <- unique(map$code[map$version == version & extraction_prefix_match(map$code, prefixes)])
    owners <- Reduce(`+`, lapply(c(factors, pool), function(entry) {
      as.integer(extraction_prefix_match(codes, entry[[field]]))
    }))
    expect_equal(owners, rep(1L, length(codes)), info = paste(codes[owners != 1L], collapse = ", "))
  }
  exceptions <- c("Z720", gems[["10"]]$V1[grepl("^F172.[389]$", gems[["10"]]$V1)])
  expect_setequal(unmatched, exceptions)
})
