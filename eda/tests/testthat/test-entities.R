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
