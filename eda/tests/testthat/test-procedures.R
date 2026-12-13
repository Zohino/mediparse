test_that("mapy CCS zachovávají počty, normalizované kódy a oficiální popisky", {
  ccs <- read_ccs("procedures")
  expect_equal(sum(ccs$map$version == 9L), 3948)
  expect_equal(sum(ccs$map$version == 10L), 80492)
  expect_equal(nrow(ccs$labels), 231L)
  expect_equal(ccs$icd10_missing, c("57", "68", "140", "143", "151", "169", "206"))
  expect_equal(ccs$map$kategorie[ccs$map$code == "9604" & ccs$map$version == 9L], "216")
  expect_equal(ccs$map$kategorie[ccs$map$code == "0BH17EZ" & ccs$map$version == 10L], "216")
  expect_equal(ccs$labels$nazev[ccs$labels$kategorie == "216"],
    "Respiratory intubation and mechanical ventilation")
  expect_false(any(grepl("'|^ | $", c(ccs$map$code, ccs$map$kategorie))))
})

procedure_fixture <- function(env = parent.frame()) {
  diagnoses <- data.frame(hadm_id = paste0("h", 1:4), icd_code = "I10",
    icd_version = c("9", "10", "10", "10"))
  procedures <- data.frame(hadm_id = rep(paste0("h", 1:3), each = 2),
    icd_code = c("9604", "3893", "0BH17EZ", "5A1955Z", "02HV33Z", "ZZZZZZZ"),
    icd_version = c("9", "9", rep("10", 4)))
  mimic_con(discharge = notes_for(diagnoses), diagnoses_icd = diagnoses,
    procedures_icd = procedures, env = env)
}

test_that("souhrn výkonů zahrnuje i zprávy bez výkonu", {
  con <- procedure_fixture()
  summary <- procedure_summary(con)
  expect_equal(unlist(summary[c("notes", "with_procedure", "n9", "n10")]),
    c(notes = 4, with_procedure = 3, n9 = 1, n10 = 2))
  expect_equal(summary$per_note$n_codes, c(2, 2, 2))
})

test_that("prevalence počítá kategorii jednou a éry podle diagnóz včetně zpráv bez výkonu", {
  con <- procedure_fixture()
  prevalence <- ccs_prevalence(con, read_ccs("procedures"), procedure_codes(con))
  expect_equal(nrow(prevalence), 231L)
  selected <- prevalence[prevalence$kandidat %in% c("216", "54"), ]
  expect_equal(selected$n, c(2, 2))
  expect_equal(selected$n9, c(1, 1))
  expect_equal(selected$n10, c(1, 1))
  expect_equal(selected$celkem, c(4, 4))
  expect_equal(selected$celkem9, c(1, 1))
  expect_equal(selected$celkem10, c(3, 3))
  expect_true(all(prevalence$n[!prevalence$kandidat %in% c("216", "54")] == 0))
  absent <- prevalence[prevalence$n == 0, ]
  expect_true(all(absent$celkem == 4))
  expect_true(all(absent$celkem9 == 1))
  expect_true(all(absent$celkem10 == 3))
  expect_true(all(absent$podil == 0))
  gaps <- era_gaps(selected)
  expect_setequal(gaps$gaps$kandidat, c("216", "54"))
  expect_equal(gaps$gaps$podil9, c(1, 1))
  expect_equal(gaps$gaps$podil10, c(1/3, 1/3))
})

test_that("kandidáty vybírá přesná hranice jednoho procenta bez minima počtu", {
  rows <- data.frame(kandidat = c("54", "216", "47", "58"),
    n = c(25, 10, 10, 9), celkem = 1000)
  expect_equal(ccs_candidates(rows)$kandidat, c("54", "47", "216"))
  expect_equal(ccs_candidates(data.frame(kandidat = "16", n = 9, celkem = 500))$kandidat, "16")
  expect_equal(nrow(ccs_candidates(data.frame(kandidat = "16", n = 0, celkem = 0))), 0L)
})

test_that("žebříček výkonů skryje devět zpráv a zveřejní deset s názvem", {
  procedures <- rbind(bulk("9604", "9", 9), bulk("3893", "9", 10))
  diagnoses <- procedures
  diagnoses$icd_code <- "4019"
  titles <- data.frame(icd_code = c("9604", "3893"), icd_version = "9",
    long_title = c("Intubace", "Katetrizace"))
  con <- mimic_con(discharge = notes_for(diagnoses), diagnoses_icd = diagnoses,
    procedures_icd = procedures, d_icd_procedures = titles)
  ranking <- procedure_ranking(con, 9L)
  expect_equal(ranking$kod, "3893")
  expect_equal(ranking$nazev, "Katetrizace")
  expect_equal(ranking$n, 10)
})

test_that("zpráva s NULL kódem diagnózy zůstává v celkové prevalenci výkonů", {
  diagnoses <- data.frame(hadm_id = "h1", icd_code = NA_character_, icd_version = "10")
  con <- mimic_con(discharge = notes_for(diagnoses), diagnoses_icd = diagnoses,
    procedures_icd = data.frame(hadm_id = "h1", icd_code = "9604", icd_version = "9"))

  prevalence <- ccs_prevalence(con, read_ccs("procedures"), procedure_codes(con))
  row <- prevalence[prevalence$kandidat == "216", ]

  expect_equal(row$n, 1)
  expect_equal(c(row$n9, row$n10), c(0, 0))
  expect_equal(c(row$celkem, row$celkem9, row$celkem10), c(1, 0, 0))
})

test_that("pokrytí CCS rozlišuje mapované a neznámé kódy obou verzí", {
  con <- procedure_fixture()
  coverage <- ccs_coverage(con, read_ccs("procedures"), procedure_codes(con))
  expect_equal(coverage$version, c(9L, 10L))
  expect_equal(coverage$rows, c(2, 4))
  expect_equal(coverage$mapped, c(2, 3))
})

test_that("éry kategorií zůstávají odlišné a více kódů ICD-9 nezvýší počet zpráv", {
  diagnoses <- data.frame(hadm_id = c("h1", "h2"), icd_code = c("4019", "I10"),
    icd_version = c("9", "10"))
  con <- mimic_con(discharge = notes_for(diagnoses), diagnoses_icd = diagnoses,
    procedures_icd = data.frame(hadm_id = c("h1", "h1", "h2"),
      icd_code = c("9604", "9671", "02HV33Z"), icd_version = c("9", "9", "10")))
  prevalence <- ccs_prevalence(con, read_ccs("procedures"), procedure_codes(con))
  rows <- prevalence[match(c("216", "54"), prevalence$kandidat), ]

  expect_equal(rows$n, c(1, 1))
  expect_equal(rows$n9, c(1, 0))
  expect_equal(rows$n10, c(0, 1))
  expect_equal(rows$celkem9, c(1, 1))
  expect_equal(rows$celkem10, c(1, 1))
})

test_that("prevalence dodává pořadí kategorií a podíl i pro prázdný korpus", {
  con <- procedure_fixture()
  rows <- ccs_prevalence(con, read_ccs("procedures"), procedure_codes(con))
  expect_equal(utils::head(rows$kandidat, 2), c("54", "216"))
  expect_equal(utils::head(rows$podil, 2), c(0.5, 0.5))
  expect_equal(rows$kandidat[rows$n == 0],
    as.character(sort(as.integer(rows$kandidat[rows$n == 0]))))
  con <- mimic_con()
  empty <- ccs_prevalence(con, read_ccs("procedures"), procedure_codes(con))
  expect_length(empty$podil, 231L)
  expect_true(all(is.na(empty$podil)))
})
