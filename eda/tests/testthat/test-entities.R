test_categories <- function() read_extraction_categories(extraction_categories_path(), REAL_LEXICON())

entity_terms <- function(diagnoses) {
  list(diagnoses = diagnoses,
    symptoms = list(R55 = list(keywords_en = "syncope", acronyms_en = character(), label_en = "Syncope and collapse")),
    procedures = list(`44` = list(keywords_en = "coronary artery bypass", acronyms_en = character())),
    health_factors = read_extraction_terms(extraction_terms_path())$health_factors["smoking"],
    drugs = list(heparin = list(names = "heparin", keywords_en = "heparin", acronyms_en = character())))
}

test_that("diagnóza má kód jen z nesymptomových kódů mimo předpony poolu", {
  con <- corpus_con(rep("x", 4), codes = c("I480", "I471", "R079", "I10"))
  pool <- read_candidates(candidates_path())
  pairs <- ccs_pairs(con, read_ccs("diagnoses"), codes_without_prefixes(con, pool))
  out <- DBI::dbGetQuery(con, paste("SELECT DISTINCT * FROM", pairs, "ORDER BY note_id"))
  expect_equal(out, data.frame(note_id = c("n2", "n4"), kandidat = c("106", "98")))
})

test_that("ICD-9 kód pod předponou poolu se odečte", {
  con <- diag_con(rbind(bulk("42731", "9", 1), bulk("4270", "9", 1)))
  pairs <- ccs_pairs(con, read_ccs("diagnoses"), codes_without_prefixes(con, read_candidates(candidates_path())))
  out <- DBI::dbGetQuery(con, paste("SELECT * FROM", pairs))
  expect_equal(out, data.frame(note_id = "n-4270-v9-1", kandidat = "106"))
})

test_that("lék má kód z kteréhokoli názvu a počítá se jednou", {
  con <- corpus_con(c("a", "b", "c", "d"), prescriptions = data.frame(
    hadm_id = c("h1", "h1", "h2", "h3", "h4"),
    drug = c("Heparin", "heparin  sodium", "Lasix 40 mg", "Unknownium", "ACETAMINOPHEN "), drug_type = "MAIN"))
  use_drug_names(c(Heparin = "heparin", `heparin  sodium` = "heparin", `Lasix 40 mg` = "furosemide",
    `ACETAMINOPHEN ` = "acetaminophen"))
  out <- DBI::dbGetQuery(con, paste("SELECT * FROM", drug_entity_pairs(con), "ORDER BY note_id"))
  expect_equal(out, data.frame(note_id = c("n1", "n2", "n4"),
    kandidat = c("heparin", "furosemide", "acetaminophen")))
})

entity_fixture <- function() {
  out <- data.frame(kandidat = c("a", "b", "c"), stitek = c("A", "B", "C"),
    icd = c(2, 4, 1), zminka = c(5, 5, 0), tvrzeni = c(5, 0, 0),
    icd_zminka = c(1, 3, 0), icd_tvrzeni = c(1, 0, 0), celkem = 10)
  out$p_icd_zminka <- out$icd_zminka / out$zminka
  out$p_zminka_icd <- out$icd_zminka / out$icd
  out
}

verified_categories <- function(df) {
  list(diagnoses = df, symptoms = df[0, ], procedures = df[0, ], health_factors = df[0, ], hospital_medications = df[0, ])
}

test_that("entity_agreement vrátí pět ověřovaných kategorií seřazených podle P(kód+ | zmínka)", {
  texts <- c("SVT seen.", "Hypertension.", "Hypertension again.", "Nothing.", "Nothing.", "Cirrhosis.")
  con <- corpus_con(texts,
    codes = c("I471", "I10", "Z99", "I480", "I471", "K743"),
    prescriptions = data.frame(hadm_id = "h1", drug = "Heparin", drug_type = "MAIN"))
  terms <- entity_terms(list(
    `98` = list(keywords_en = "hypertension", acronyms_en = character()),
    `151` = list(keywords_en = "cirrhosis", acronyms_en = character()),
    `106` = list(keywords_en = "supraventricular tachycardia", acronyms_en = "SVT"),
    `99` = list(keywords_en = "renovascular hypertension", acronyms_en = character())))
  sections_of(con, lapply(texts, function(text) c(other = text)))
  use_drug_names(c(Heparin = "heparin"))
  out <- entity_agreement(con, terms, read_candidates(candidates_path()),
    read_text_mentions(text_mentions_path())$negation, test_categories())
  expect_equal(names(out), c("diagnoses", "symptoms", "procedures", "health_factors", "hospital_medications"))
  expect_equal(out$diagnoses$kandidat, c("151", "106", "98", "99"))
  expect_equal(out$diagnoses$icd, c(1, 2, 1, 0))
  expect_equal(out$diagnoses$stitek[out$diagnoses$kandidat == "106"], "106 Cardiac dysrhythmias")
  expect_equal(out$diagnoses$p_icd_zminka, c(1, 1, 0.5, NaN))
  expect_equal(out$diagnoses$p_zminka_icd, c(1, 0.5, 1, NaN))
  expect_equal(out$procedures$stitek, "44 Coronary artery bypass graft (CABG)")
  expect_equal(out$symptoms$stitek, "R55 Syncope and collapse")
  expect_equal(out$hospital_medications$stitek, "heparin")
  expect_equal(c(out$hospital_medications$icd, out$hospital_medications$zminka), c(1, 0))
})

test_that("entity_summary spočítá entity, bez zmínky a mediány definovaných podílů", {
  out <- entity_summary(verified_categories(entity_fixture()), test_categories())
  expect_equal(out$kategorie, c("Diagnózy", "Symptomy", "Výkony", "Faktory zdravotního stavu", "Léky v nemocnici"))
  expect_equal(out$entit, c(3, 0, 0, 0, 0))
  expect_equal(out$bez_zminky, c(1, 0, 0, 0, 0))
  expect_equal(out$median_p_icd_zminka, c(0.4, NA, NA, NA, NA))
  expect_equal(out$median_p_zminka_icd, c(0.5, NA, NA, NA, NA))
})

test_that("entity_points vynechá entity s nedefinovaným podílem", {
  out <- entity_points(verified_categories(entity_fixture()), test_categories())
  expect_equal(nrow(out), 2L)
  expect_equal(out$p_zminka_icd, c(0.5, 0.75))
  expect_equal(out$p_icd_zminka, c(0.2, 0.6))
  expect_equal(as.character(out$kategorie), c("Diagnózy", "Diagnózy"))
  expect_equal(levels(out$kategorie), c("Diagnózy", "Symptomy", "Výkony", "Faktory zdravotního stavu", "Léky v nemocnici"))
})

test_that("entity_export zachová celé počty a klíče kategorií", {
  df <- data.frame(kandidat = "106", stitek = "106 Cardiac dysrhythmias",
    icd = 50, zminka = 40, tvrzeni = 30, icd_zminka = 9, icd_tvrzeni = 6, celkem = 200)
  out <- entity_export(verified_categories(df))
  expect_equal(names(out), c("diagnoses", "symptoms", "procedures", "health_factors", "hospital_medications"))
  expect_equal(out$diagnoses$klic[1], "106")
  expect_equal(out$diagnoses$icd[1], 50)
  expect_equal(out$diagnoses$icd_tvrzeni[1], 6)
  expect_equal(out$diagnoses$celkem[1], 200)
  expect_match(jsonlite::toJSON(out, auto_unbox = TRUE), '"icd":50', fixed = TRUE)
  expect_equal(nrow(out$symptoms), 0L)
  expect_match(jsonlite::toJSON(out, auto_unbox = TRUE), '"symptoms":[]', fixed = TRUE)
})

test_that("read_extraction_categories načte sedm kategorií", {
  out <- test_categories()
  expect_equal(names(out), c("diagnoses", "symptoms", "procedures", "health_factors", "hospital_medications", "home_medications", "allergies"))
  expect_identical(out$home_medications$reference, NA_character_)
  expect_identical(out$allergies$reference, NA_character_)
  expect_equal(out$allergies$sections, "allergies")
})

CATEGORY_INVALID <- list(
  json = c('{', ''),
  top_key = c('"categories": {', '"extra": 1, "categories": {'),
  empty_key = c('"diagnoses": {', '"": {'),
  duplicate_key = c('"symptoms": {', '"diagnoses": {'),
  unknown_field = c('"label_cs": "Diagnózy"', '"extra": 1, "label_cs": "Diagnózy"'),
  empty_label = c('"label_cs": "Diagnózy"', '"label_cs": ""'),
  empty_sections = c('[\n        "medications_on_admission"\n      ]', '[]'),
  scalar_sections = c('[\n        "allergies"\n      ]', '"allergies"'),
  remainder_array = c('[\n        "allergies"\n      ]', '["remainder"]'),
  object_sections = c('[\n        "allergies"\n      ]', '{"a": "allergies"}'),
  array_reference = c('"reference": "procedures_icd"', '"reference": ["procedures_icd"]'),
  missing_label = c('"label_cs": "Diagnózy",', ''),
  unknown_class = c('"entity_class": "diagnoses"', '"entity_class": "labs"'),
  two_remainders = c('[\n        "medications_on_admission"\n      ]', '"remainder"'),
  no_remainder = c('    "procedures": {\n      "label_cs": "Výkony",\n      "entity_class": "procedures",\n      "reference": "procedures_icd",\n      "sections": "remainder"\n    },\n', ''),
  unknown_section = c('"medications_on_admission"', '"nonexistent"'),
  other_section = c('"medications_on_admission"', '"other"'),
  duplicate_section = c('"medications_on_admission"', '"allergies"'),
  wrong_reference = c('"reference": "diagnoses_icd"', '"reference": "prescriptions"'),
  section_reference = c('"reference": null', '"reference": "prescriptions"')
)
for (case in names(CATEGORY_INVALID)) {
  test_that(paste("read_extraction_categories odmítne neplatný config", case), {
    original <- paste(readLines(extraction_categories_path()), collapse = "\n")
    replacement <- CATEGORY_INVALID[[case]]
    changed <- sub(replacement[[1]], replacement[[2]], original, fixed = TRUE)
    expect_false(identical(changed, original))
    path <- withr::local_tempfile(fileext = ".json")
    writeLines(changed, path)
    expect_error(read_extraction_categories(path, REAL_LEXICON()),
      "Neplatný config extraction_categories.json")
  })
}

test_that("entity_agreement měří léky v nemocnici bez alergií a domácí medikace", {
  con <- corpus_con(c("Allergies:\nheparin\n\nBrief Hospital Course:\nnone\n",
    "Medications on Admission:\nheparin\n", "Brief Hospital Course:\nstarted heparin\n",
    "Discharge Medications:\nheparin\n"),
    prescriptions = data.frame(hadm_id = c("h2", "h3"), drug = "Heparin", drug_type = "MAIN"))
  sections_of(con, list(
    c(other = "", allergies = "Allergies:\nheparin\n\n", hospital_course = "Brief Hospital Course:\nnone\n"),
    c(other = "", medications_on_admission = "Medications on Admission:\nheparin\n"),
    c(other = "", hospital_course = "Brief Hospital Course:\nstarted heparin\n"),
    c(other = "", discharge_medications = "Discharge Medications:\nheparin\n")))
  terms <- entity_terms(list(`98` = list(keywords_en = "hypertension", acronyms_en = character())))
  use_drug_names(c(Heparin = "heparin"))
  out <- entity_agreement(con, terms, read_candidates(candidates_path()),
    read_text_mentions(text_mentions_path())$negation, test_categories())
  expect_equal(names(out), c("diagnoses", "symptoms", "procedures", "health_factors", "hospital_medications"))
  expect_equal(unlist(out$hospital_medications[1, c("icd", "zminka", "icd_zminka", "celkem")], use.names = FALSE), c(2, 2, 1, 4))
  expect_equal(c(out$hospital_medications$p_icd_zminka, out$hospital_medications$p_zminka_icd), c(0.5, 0.5))
})

test_that("category_texts nechá třídy bez dalších kategorií nad discharge", {
  categories <- test_categories()
  for (key in c("diagnoses", "symptoms", "procedures", "health_factors")) {
    expect_identical(category_texts(NULL, categories, key), "discharge")
  }
  expect_setequal(assigned_sections(categories, "drugs"), c("medications_on_admission", "allergies"))
})

test_that("faktory se měří samostatně a jejich kódy nezvedají diagnózu 661", {
  texts <- c("Opioid abuse.", "Former smoker.", "Denies tobacco use.", "Opioid abuse.")
  con <- corpus_con(texts, codes = c("F17210", "Z87891", "I10", "F1110"))
  sections_of(con, lapply(texts, function(text) c(other = text)))
  terms <- entity_terms(list(`661` = list(keywords_en = "opioid abuse", acronyms_en = character())))
  terms$health_factors$smoking$keywords_en <- c("former smoker", "tobacco use")
  candidates <- read_candidates(candidates_path())
  codes_without_prefixes(con, candidates)

  use_drug_names(c(Heparin = "heparin"))
  out <- entity_agreement(con, terms, candidates,
    read_text_mentions(text_mentions_path())$negation, test_categories())

  expect_equal(unlist(out$diagnoses[1, c("icd", "zminka", "icd_zminka")], use.names = FALSE), c(1, 2, 1))
  expect_equal(unlist(out$health_factors[1, c("icd", "zminka", "tvrzeni", "icd_zminka", "icd_tvrzeni")], use.names = FALSE), c(2, 2, 1, 1, 1))
  expect_equal(out$health_factors$stitek, "Kouření a užívání tabáku")
})

test_that("kouření počítá kódy ICD-9 jen v příslušné verzi", {
  con <- diag_con(rbind(bulk("3051", "9", 1), bulk("V1582", "9", 1), bulk("3051", "10", 1)))
  factors <- read_extraction_terms(extraction_terms_path())$health_factors
  out <- DBI::dbGetQuery(con, paste("SELECT note_id, kandidat FROM", candidate_notes(con, factors), "ORDER BY note_id"))
  expect_equal(out, data.frame(note_id = c("n-3051-v9-1", "n-V1582-v9-1"), kandidat = c("smoking", "smoking")))
})
