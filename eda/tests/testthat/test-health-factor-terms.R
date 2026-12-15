factor_matches <- function(key, texts) {
  con <- mimic_con()
  entry <- read_extraction_terms(extraction_terms_path())$health_factors[[key]]
  pattern <- DBI::dbQuoteString(con, mention_pattern(entry$keywords_en, entry$acronyms_en))
  vapply(texts, function(text) {
    DBI::dbGetQuery(con, sprintf("SELECT regexp_matches(%s, %s) AS matched",
      DBI::dbQuoteString(con, text), pattern))$matched
  }, logical(1), USE.NAMES = FALSE)
}

test_that("faktory nezaměňují pomůcky a laboratorní vyšetření za stav pacienta", {
  expect_equal(factor_matches("nonadherence", c(
    "Non-adherent dressing.", "Noncompliant balloon.",
    "Noncompliant with treatment.", "Non-compliant with treatment.",
    "Nonadherent with medication.", "Non-adherent with medication.",
    "Nonadherent to treatment.", "Non-adherent to treatment.", "Noncompliance."
  )), c(FALSE, FALSE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE))
  expect_equal(factor_matches("long_term_anticoagulants", c(
    "Lupus anticoagulant: negative.", "Anticoagulants continued."
  )), c(FALSE, TRUE))
  expect_equal(factor_matches("long_term_antiplatelets", c(
    "Antiplatelet antibodies.", "Antiplatelet therapy.", "Antiplatelet agent.",
    "Antiplatelet agents.", "Antiplatelets continued."
  )), c(FALSE, TRUE, TRUE, TRUE, TRUE))
})

test_that("profylaxe a léčba bez údaje o trvání nejsou dlouhodobým užíváním", {
  expect_equal(factor_matches("long_term_antibiotics", c(
    "Prophylactic antibiotics.", "Antibiotic prophylaxis.", "Chronic antibiotics."
  )), c(FALSE, FALSE, TRUE))
  expect_equal(factor_matches("long_term_aspirin", c(
    "Aspirin therapy.", "Daily aspirin."
  )), c(FALSE, TRUE))
})

test_that("faktory rozpoznají schválené varianty bez spojovníku a jednotná čísla", {
  variants <- list(
    smoking = "Ex smoker.",
    long_term_nsaids = c("Long term nsaid.", "Long term nsaids."),
    long_term_antibiotics = "Long term antibiotics.",
    long_term_steroids = c("Long term steroids.", "Chronic corticosteroid.", "Inhaled corticosteroid."),
    long_term_aspirin = "Long term aspirin.",
    long_term_insulin = "Long term insulin."
  )
  for (key in names(variants)) {
    expect_true(all(factor_matches(key, variants[[key]])), info = key)
  }
})
