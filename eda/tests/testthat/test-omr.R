test_that("vnořená okna měření používají data přijetí a propuštění zprávy", {
  rows <- omr_prevalence(outcome_fixture())
  expect_equal(rows$kandidat, c("krevní tlak", "hmotnost", "výška", "BMI", "eGFR"))
  expect_equal(rows$n, c(1, 1, 0, 0, 1))
  expect_equal(rows$n9, c(1, 0, 0, 0, 0))
  expect_equal(rows$n10, c(0, 1, 0, 0, 1))
  expect_equal(rows$podil, c(0.2, 0.2, 0, 0, 0.2))
  expect_equal(rows$okno30, c(1, 1, 0, 1, 1))
  expect_equal(rows$kdykoli, c(3, 2, 2, 1, 1))
  expect_equal(rows$celkem, rep(5, 5))
  expect_equal(rows$celkem9, rep(3, 5))
  expect_equal(rows$celkem10, rep(3, 5))
})

test_that("názvy měření a kvantily pocházejí jen od pacientů korpusu", {
  rows <- omr_names(outcome_fixture())
  expect_equal(rows$result_name, c("Blood Pressure", "Blood Pressure Sitting", "Weight (Lbs)",
    "Weight", "Height (Inches)", "Height", "BMI (kg/m2)", "eGFR", "jiná hodnota"))
  expect_equal(rows$rows, rep(1, 9))
  expect_equal(rows$parsed, c(1, 1, 1, 1, 1, 1, 1, 0, 1))
  expect_equal(rows$median, rep(NA_real_, 9))
  expect_true(is.na(rows$mereni[rows$result_name == "jiná hodnota"]))
})

test_that("kvantily hmotnosti používají všechny řádky s lineární interpolací", {
  codes <- bulk("4019", "9", 1)
  notes <- notes_for(codes)
  con <- mimic_con(discharge = notes, diagnoses_icd = codes,
    omr = data.frame(subject_id = notes$subject_id, chartdate = "2150-01-01",
      result_name = "Weight (Lbs)", result_value = as.character(seq(100, 1000, 100))))
  rows <- omr_names(con)
  expect_equal(rows$median, 550)
  expect_equal(rows$q1, 325)
  expect_equal(rows$q3, 775)
})

test_that("prázdný korpus nemá řádky měření a prevalence je nedefinovaná", {
  con <- mimic_con()
  expect_equal(nrow(omr_names(con)), 0L)
  rows <- omr_prevalence(con)
  expect_equal(rows$n, rep(0, 5))
  expect_true(all(is.na(rows$podil)))
})

test_that("nedokumentovaný název měření se zveřejní jen jako jiná hodnota", {
  codes <- bulk("4019", "9", 1)
  notes <- notes_for(codes)
  con <- mimic_con(discharge = notes, diagnoses_icd = codes,
    omr = data.frame(subject_id = notes$subject_id, chartdate = "2150-01-01",
      result_name = c("Weight", "Pulse"), result_value = c("80", "70")))
  rows <- omr_names(con)
  expect_equal(rows$result_name, c("Weight", "jiná hodnota"))
  expect_equal(rows$rows, c(1, 1))
  expect_false("Pulse" %in% rows$result_name)
})


test_that("kvantily devíti řádků se skryjí", {
  codes <- bulk("4019", "9", 1)
  notes <- notes_for(codes)
  con <- mimic_con(discharge = notes, diagnoses_icd = codes,
    omr = data.frame(subject_id = notes$subject_id, chartdate = "2150-01-01",
      result_name = "Weight (Lbs)", result_value = as.character(seq(100, 900, 100))))
  rows <- omr_names(con)
  expect_true(all(is.na(rows[c("median", "q1", "q3")])))
})

test_that("text přírůstků oken uvádí rozdíly v procentních bodech", {
  rows <- omr_prevalence(outcome_fixture())
  expect_equal(window_gain_text(rows, 5), paste0(
    "krevní tlak: od 30 dní před přijetím +0,0 procentního bodu, kdykoli +40,0 procentního bodu proti hospitalizaci; ",
    "hmotnost: od 30 dní před přijetím +0,0 procentního bodu, kdykoli +20,0 procentního bodu proti hospitalizaci; ",
    "výška: od 30 dní před přijetím +0,0 procentního bodu, kdykoli +40,0 procentního bodu proti hospitalizaci; ",
    "BMI: od 30 dní před přijetím +20,0 procentního bodu, kdykoli +20,0 procentního bodu proti hospitalizaci; ",
    "eGFR: od 30 dní před přijetím +0,0 procentního bodu, kdykoli +0,0 procentního bodu proti hospitalizaci"
  ))
})
