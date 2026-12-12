drug_fixture <- function(env = parent.frame()) {
  diagnoses <- data.frame(hadm_id = c("h1", "h2", "h3", "h4", "h4"),
    icd_code = c("4019", "I10", "I10", "4019", "I10"),
    icd_version = c("9", "10", "10", "9", "10"))
  notes <- notes_for(data.frame(hadm_id = paste0("h", 1:5)))
  notes$note_id <- paste0("n", 1:5)
  prescriptions <- data.frame(
    hadm_id = c("h1", "h1", "h2", "h2", "h3", "h4", "h4", "h4", "h5"),
    drug = c("Heparin", "HEPARIN ", "Heparin", "Sodium  Chloride 0.9%", "   ",
      "Furosemide", NA, "Ondansetron", "Warfarin"),
    drug_type = c("MAIN", "MAIN", "MAIN", "BASE", "MAIN", "MAIN", "MAIN", NA, "MAIN"))
  pharmacy <- data.frame(hadm_id = c("h1", "h3", "h5"),
    medication = c("heparin", "Insulin", "Warfarin"))
  mimic_con(discharge = notes, diagnoses_icd = diagnoses,
    prescriptions = prescriptions, pharmacy = pharmacy, env = env)
}

test_that("souhrn léků počítá neprázdné názvy jen ve vstupním korpusu", {
  summary <- drug_summary(drug_fixture())
  expect_equal(unlist(summary[c("notes", "with_rx", "with_pharmacy", "pharmacy_without_rx",
    "raw_names", "names", "pharmacy_names", "shared")]),
    c(notes = 4, with_rx = 3, with_pharmacy = 2, pharmacy_without_rx = 1,
      raw_names = 5, names = 4, pharmacy_names = 2, shared = 1))
  expect_equal(summary$per_note$n_drugs, c(1, 2, 2))
})

test_that("prevalence léků deduplikuje názvy a používá éry diagnóz", {
  rows <- drug_prevalence(drug_fixture())
  expect_equal(rows$kandidat, c("heparin", "furosemide", "ondansetron", "sodium chloride 0.9%"))
  expect_equal(rows$n, c(2, 1, 1, 1))
  expect_equal(rows$n9, c(1, 1, 1, 0))
  expect_equal(rows$n10, c(1, 1, 1, 1))
  expect_equal(rows$celkem, rep(4, 4))
  expect_equal(rows$celkem9, rep(2, 4))
  expect_equal(rows$celkem10, rep(3, 4))
})

test_that("typy zahrnují i řádky bez názvu a MAIN se měří po řádcích", {
  con <- drug_fixture()
  types <- drug_types(con)
  expect_equal(types$typ, c("MAIN", "BASE", "ADDITIVE", "jiný nebo neuvedený"))
  expect_equal(types$rows, c(6, 1, 0, 1))
  expect_equal(types$notes, c(4, 1, 0, 1))
  main <- drug_main_share(con)
  expect_equal(main$main[match(c("heparin", "sodium chloride 0.9%", "ondansetron",
    "furosemide"), main$kandidat)], c(1, 0, 0, 1))
})

test_that("kandidát léku splní zároveň procento i minimum deseti zpráv", {
  rows <- data.frame(kandidat = c("c", "a", "d", "b"), n = c(12, 10, 10, 9), celkem = 1000)
  rows$podil <- rows$n / rows$celkem
  expect_equal(drug_candidates(rows)$kandidat, c("c", "a", "d"))
  expect_equal(nrow(drug_candidates(data.frame(kandidat = "x", n = 9,
    celkem = 500, podil = 9/500))), 0L)
  expect_equal(nrow(drug_candidates(data.frame(kandidat = "x", n = 0,
    celkem = 0, podil = NA_real_))), 0L)
})

test_that("práh názvů skryje devět zpráv a zveřejní deset", {
  diagnoses <- rbind(bulk("4019", "9", 9, "a"), bulk("4019", "9", 10, "w"))
  prescriptions <- data.frame(hadm_id = diagnoses$hadm_id,
    drug = c(rep("Aspirin", 9), rep("Warfarin", 10)), drug_type = "MAIN")
  con <- mimic_con(discharge = notes_for(diagnoses), diagnoses_icd = diagnoses,
    prescriptions = prescriptions)
  expect_equal(drug_published(drug_prevalence(con))$kandidat, "warfarin")
})

test_that("prázdný korpus dává nulové souhrny a prázdné kandidáty", {
  con <- mimic_con()
  summary <- drug_summary(con)
  expect_true(all(unlist(summary[setdiff(names(summary), "per_note")]) == 0))
  expect_length(summary$per_note$n_drugs, 0)
  expect_equal(nrow(drug_candidates(drug_prevalence(con))), 0L)
  expect_equal(drug_types(con)$rows, rep(0, 4))
  expect_equal(nrow(drug_table(drug_prevalence(con), drug_main_share(con))), 0L)
})

test_that("tabulka léků přiřazuje MAIN podle názvu při odlišném pořadí", {
  con <- drug_fixture()
  rows <- drug_prevalence(con)
  main <- drug_main_share(con)
  table <- drug_table(rows, main[rev(seq_len(nrow(main))), ])
  expect_equal(table$nazev, rows$kandidat)
  expect_equal(table$main, c("100,0", "100,0", "0,0", "0,0"))
  expect_equal(table$korpus, c("50,0", "25,0", "25,0", "25,0"))
})

test_that("výdej bez předpisu odlišuje průnik od doplňku zpráv", {
  con <- drug_fixture()
  DBI::dbExecute(con, "CREATE OR REPLACE VIEW pharmacy AS
    SELECT * FROM (VALUES ('h1', 'heparin'), ('h2', 'heparin'), ('h3', 'Insulin'))
      AS p(hadm_id, medication)")
  expect_equal(drug_summary(con)$pharmacy_without_rx, 1)
})
