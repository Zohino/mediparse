test_that("diagnóza má kód jen z nesymptomových kódů mimo předpony poolu", {
  con <- corpus_con(rep("x", 4), codes = c("I480", "I471", "R079", "I10"))
  pool <- read_candidates(candidates_path())
  pairs <- ccs_pairs(con, read_ccs("diagnoses"), pool_free_codes(con, pool))
  out <- DBI::dbGetQuery(con, paste("SELECT DISTINCT * FROM", pairs, "ORDER BY note_id"))
  expect_equal(out, data.frame(note_id = c("n2", "n4"), kandidat = c("106", "98")))
})

test_that("ICD-9 kód pod předponou poolu se odečte", {
  con <- diag_con(rbind(bulk("42731", "9", 1), bulk("4270", "9", 1)))
  pairs <- ccs_pairs(con, read_ccs("diagnoses"), pool_free_codes(con, read_candidates(candidates_path())))
  out <- DBI::dbGetQuery(con, paste("SELECT * FROM", pairs))
  expect_equal(out, data.frame(note_id = "n-4270-v9-1", kandidat = "106"))
})

test_that("lék má kód z kteréhokoli názvu a počítá se jednou", {
  con <- corpus_con(c("a", "b", "c"), prescriptions = data.frame(
    hadm_id = c("h1", "h1", "h2", "h3"),
    drug = c("Heparin", "heparin  sodium", "Aspirin", "Unknownium"), drug_type = "MAIN"))
  drugs <- list(heparin = list(names = c("heparin", "heparin sodium")),
    aspirin = list(names = "aspirin"))
  out <- DBI::dbGetQuery(con, paste("SELECT * FROM", drug_entity_pairs(con, drugs), "ORDER BY note_id"))
  expect_equal(out, data.frame(note_id = c("n1", "n2"), kandidat = c("heparin", "aspirin")))
})

entity_fixture <- function() {
  out <- data.frame(kandidat = c("a", "b", "c"), stitek = c("A", "B", "C"),
    icd = c(2, 4, 1), zminka = c(5, 5, 0), tvrzeni = c(5, 0, 0),
    icd_zminka = c(1, 3, 0), icd_tvrzeni = c(1, 0, 0), celkem = 10)
  out$p_icd_zminka <- out$icd_zminka / out$zminka
  out$p_zminka_icd <- out$icd_zminka / out$icd
  out$zminka_bez_oddilu <- c(2, 4, 0)
  out$tvrzeni_bez_oddilu <- c(2, 0, 0)
  out$icd_zminka_bez_oddilu <- c(1, 3, 0)
  out$icd_tvrzeni_bez_oddilu <- c(1, 0, 0)
  out$p_icd_zminka_bez_oddilu <- c(0.5, 0.75, NaN)
  out$p_zminka_icd_bez_oddilu <- c(0.5, 0.75, 0)
  out
}

four_classes <- function(df) {
  list(diagnoses = df, symptoms = df[0, ], procedures = df[0, ], drugs = df[0, ])
}

test_that("entity_agreement vrátí čtyři třídy seřazené podle P(kód+ | zmínka)", {
  texts <- c("SVT seen.", "Hypertension.", "Hypertension again.", "Nothing.", "Nothing.", "Cirrhosis.")
  con <- corpus_con(texts,
    codes = c("I471", "I10", "Z99", "I480", "I471", "K743"),
    prescriptions = data.frame(hadm_id = "h1", drug = "Heparin", drug_type = "MAIN"))
  terms <- list(
    diagnoses = list(
      `98` = list(keywords_en = "hypertension", acronyms_en = character()),
      `151` = list(keywords_en = "cirrhosis", acronyms_en = character()),
      `106` = list(keywords_en = "supraventricular tachycardia", acronyms_en = "SVT"),
      `99` = list(keywords_en = "renovascular hypertension", acronyms_en = character())
    ),
    symptoms = list(R55 = list(keywords_en = "syncope", acronyms_en = character(), label_en = "Syncope and collapse")),
    procedures = list(`44` = list(keywords_en = "coronary artery bypass", acronyms_en = character())),
    drugs = list(heparin = list(names = "heparin", keywords_en = "heparin", acronyms_en = character()))
  )
  sections_of(con, lapply(texts, function(text) c(other = text)))
  out <- entity_agreement(con, terms, read_candidates(candidates_path()),
    read_text_mentions(text_mentions_path())$negation)
  expect_equal(names(out), c("diagnoses", "symptoms", "procedures", "drugs"))
  expect_equal(out$diagnoses$kandidat, c("151", "106", "98", "99"))
  expect_equal(out$diagnoses$icd, c(1, 2, 1, 0))
  expect_equal(out$diagnoses$stitek[out$diagnoses$kandidat == "106"], "106 Cardiac dysrhythmias")
  expect_equal(out$diagnoses$p_icd_zminka, c(1, 1, 0.5, NaN))
  expect_equal(out$diagnoses$p_zminka_icd, c(1, 0.5, 1, NaN))
  expect_equal(out$procedures$stitek, "44 Coronary artery bypass graft (CABG)")
  expect_equal(out$symptoms$stitek, "R55 Syncope and collapse")
  expect_equal(out$drugs$stitek, "heparin")
  expect_equal(c(out$drugs$icd, out$drugs$zminka), c(1, 0))
})

test_that("entity_summary spočítá entity, bez zmínky a mediány definovaných podílů", {
  out <- entity_summary(four_classes(entity_fixture()))
  expect_equal(out$entit, c(3, 0, 0, 0))
  expect_equal(out$median_p_icd_zminka_bez_oddilu, c(0.625, NA, NA, NA))
  expect_equal(out$median_p_zminka_icd_bez_oddilu, c(0.5, NA, NA, NA))
  expect_equal(out$bez_zminky, c(1, 0, 0, 0))
  expect_equal(out$median_p_icd_zminka, c(0.4, NA, NA, NA))
  expect_equal(out$median_p_zminka_icd, c(0.5, NA, NA, NA))
})

test_that("entity_points vynechá entity s nedefinovaným podílem", {
  out <- entity_points(four_classes(entity_fixture()))
  expect_equal(nrow(out), 2L)
  expect_equal(out$p_zminka_icd, c(0.5, 0.75))
  expect_equal(out$p_icd_zminka, c(0.2, 0.6))
  expect_equal(as.character(out$trida), c("Diagnózy", "Diagnózy"))
  expect_equal(levels(out$trida), c("Diagnózy", "Symptomy", "Výkony", "Léky"))
})

test_that("entity_export zachová celé počty a klíče tříd", {
  df <- data.frame(kandidat = "106", stitek = "106 Cardiac dysrhythmias",
    icd = 50, zminka = 40, tvrzeni = 30, icd_zminka = 9, icd_tvrzeni = 6, celkem = 200,
    zminka_bez_oddilu = 20, tvrzeni_bez_oddilu = 15, icd_zminka_bez_oddilu = 7, icd_tvrzeni_bez_oddilu = 4)
  out <- entity_export(four_classes(df))
  expect_equal(names(out), c("diagnoses", "symptoms", "procedures", "drugs"))
  expect_equal(out$diagnoses$klic[1], "106")
  expect_equal(out$diagnoses$icd[1], 50)
  expect_equal(out$diagnoses$icd_tvrzeni[1], 6)
  expect_equal(out$diagnoses$celkem[1], 200)
  expect_equal(out$diagnoses[c("zminka_bez_oddilu", "tvrzeni_bez_oddilu", "icd_zminka_bez_oddilu", "icd_tvrzeni_bez_oddilu")],
    df[c("zminka_bez_oddilu", "tvrzeni_bez_oddilu", "icd_zminka_bez_oddilu", "icd_tvrzeni_bez_oddilu")])
  expect_match(jsonlite::toJSON(out, auto_unbox = TRUE), '"icd":50', fixed = TRUE)
  expect_equal(nrow(out$symptoms), 0L)
  expect_match(jsonlite::toJSON(out, auto_unbox = TRUE), '"symptoms":[]', fixed = TRUE)
})


ablated_entities <- function(con) {
  terms <- list(
    diagnoses = list(
      `151` = list(keywords_en = "cirrhosis", acronyms_en = character()),
      `98` = list(keywords_en = "hypertension", acronyms_en = character())),
    symptoms = list(R55 = list(keywords_en = "syncope", acronyms_en = character(), label_en = "Syncope and collapse")),
    procedures = list(`44` = list(keywords_en = "coronary artery bypass", acronyms_en = character())),
    drugs = list(heparin = list(names = "heparin", keywords_en = "heparin", acronyms_en = character())))
  entity_agreement(con, terms, read_candidates(candidates_path()), read_text_mentions(text_mentions_path())$negation)
}

test_that("entity_agreement počítá shodu i bez zkreslujících oddílů", {
  notes <- list(
    c(other = "Hypertension noted.\n", discharge_diagnosis = "Discharge Diagnosis:\nhypertension\n"),
    c(other = "", discharge_diagnosis = "Discharge Diagnosis:\nhypertension\nheparin-induced thrombocytopenia\n"),
    c(other = "No hypertension.\n"), c(other = "", allergies = "Allergies:\nheparin\n"),
    c(other = "Heparin drip started.\n"))
  con <- corpus_con(vapply(notes, paste0, character(1), collapse = ""),
    codes = c("I10", "I10", "I10", "Z99", "Z99"),
    prescriptions = data.frame(hadm_id = "h5", drug = "Heparin", drug_type = "MAIN"))
  sections_of(con, notes)
  out <- ablated_entities(con)
  expect_equal(out$diagnoses$kandidat, c("98", "151"))
  counts <- c("icd", "zminka", "tvrzeni", "icd_zminka", "icd_tvrzeni", "celkem",
    "zminka_bez_oddilu", "tvrzeni_bez_oddilu", "icd_zminka_bez_oddilu", "icd_tvrzeni_bez_oddilu")
  expect_equal(unname(unlist(out$diagnoses[1, counts])), c(3, 3, 2, 3, 2, 5, 2, 1, 2, 1))
  expect_equal(unname(unlist(out$diagnoses[2, setdiff(counts, "celkem")])), rep(0, 9))
  expect_equal(out$diagnoses$p_icd_zminka_bez_oddilu, c(1, NaN))
  expect_equal(out$diagnoses$p_zminka_icd_bez_oddilu, c(2/3, NaN))
  expect_equal(out$diagnoses$p_icd_zminka, c(1, NaN))
  expect_equal(out$diagnoses$p_zminka_icd, c(1, NaN))
  expect_equal(c(out$drugs$icd, out$drugs$zminka, out$drugs$icd_zminka), c(1, 3, 1))
  expect_equal(c(out$drugs$zminka_bez_oddilu, out$drugs$icd_zminka_bez_oddilu), c(2, 1))
  expect_equal(out$drugs$p_icd_zminka, 1/3)
  expect_equal(out$drugs$p_icd_zminka_bez_oddilu, 0.5)
  expect_equal(out$drugs$p_zminka_icd_bez_oddilu, 1)
  expect_true(all(vapply(out, function(rows) all(rows$celkem == 5), logical(1))))
})

test_that("entity_agreement zastaví, když měření bez oddílů má jinou populaci", {
  con <- corpus_con(c("Hypertension.", "Nothing."), codes = c("I10", "Z99"))
  sections_of(con, list(c(other = "Hypertension."), c(other = "Nothing.")))
  DBI::dbExecute(con, paste("DELETE FROM", SECTIONS_TABLE, "WHERE note_id = 'n2'"))
  expect_error(ablated_entities(con), "jinou populaci")
})

test_that("DISTORTING_SECTIONS má klíč pro každou třídu a jen sekce lexikonu", {
  expect_identical(names(DISTORTING_SECTIONS), names(ENTITY_CLASSES))
  expect_true(all(lengths(DISTORTING_SECTIONS) > 0L))
  expect_true(all(unlist(DISTORTING_SECTIONS) %in% read_section_headers(section_headers_path())$sections$sekce))
  expect_identical(DISTORTING_SECTIONS$diagnoses, "discharge_diagnosis")
  expect_identical(DISTORTING_SECTIONS$symptoms, c("discharge_diagnosis", "discharge_instructions"))
  expect_identical(DISTORTING_SECTIONS$procedures, c("major_procedure", "past_medical_history"))
  expect_identical(DISTORTING_SECTIONS$drugs, c("allergies", "medications_on_admission", "discharge_medications"))
})
