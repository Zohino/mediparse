test_that("výsledky přijetí počítají korpus, délky a hranice ročního okna", {
  summary <- admission_summary(outcome_fixture())
  expect_equal(summary$notes, 5)
  expect_equal(summary$los_missing, 1)
  expect_equal(summary$los, c(0.5, 1, 2.5, 4))
  expect_equal(summary$died_in_hospital, 1)
  expect_equal(summary$died_after, 2)
})

test_that("kategorie chrání nedokumentované popisky a zachovají četnosti", {
  rows <- admission_categories(outcome_fixture())
  types <- rows[rows$atribut == "Typ přijetí", ]
  expect_equal(types$kategorie, c("ELECTIVE", "EW EMER.", "URGENT", HIDDEN_LABEL, "neuvedeno"))
  expect_equal(types$n, c(1, 1, 1, 1, 1))
  for (attribute in c("Odkud", "Kam")) {
    places <- rows[rows$atribut == attribute, ]
    expect_equal(places$kategorie, c(HIDDEN_LABEL, "neuvedeno"))
    expect_equal(places$n, c(4, 1))
  }
})

test_that("místo s deseti zprávami se zveřejní, s devíti skončí v koši", {
  codes <- rbind(bulk("4019", "9", 10, "home"), bulk("4019", "9", 9, "rehab"))
  con <- mimic_con(discharge = notes_for(codes), diagnoses_icd = codes,
    admissions = data.frame(hadm_id = codes$hadm_id,
      discharge_location = c(rep("HOME", 10), rep("REHAB", 9))))
  rows <- admission_categories(con)
  places <- rows[rows$atribut == "Kam", ]
  expect_equal(places$kategorie, c("HOME", HIDDEN_LABEL))
  expect_equal(places$n, c(10, 9))
})

test_that("záporná délka pobytu je chybějící", {
  codes <- bulk("4019", "9", 1)
  con <- mimic_con(discharge = notes_for(codes), diagnoses_icd = codes,
    admissions = data.frame(hadm_id = codes$hadm_id,
      admittime = "2150-01-02 00:00:00", dischtime = "2150-01-01 00:00:00"))
  summary <- admission_summary(con)
  expect_equal(summary$los_missing, 1)
  expect_length(summary$los, 0)
})

test_that("prázdný korpus dává nulový souhrn přijetí a prázdné kategorie", {
  con <- mimic_con()
  summary <- admission_summary(con)
  expect_equal(unlist(summary[c("notes", "los_missing", "died_in_hospital", "died_after")]),
    c(notes = 0, los_missing = 0, died_in_hospital = 0, died_after = 0))
  expect_length(summary$los, 0)
  expect_equal(nrow(admission_categories(con)), 0L)
})
