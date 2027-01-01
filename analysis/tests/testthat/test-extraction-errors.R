EXTRACTION_ERROR_FIXTURES <- stats::setNames(
  file.path("../../../tests/fixtures/contracts", paste0(c("extraction_errors", "extraction_error_expressions", "extraction_error_cues"), ".parquet")),
  c("errors", "expressions", "cues")
)

extraction_errors_chain <- function(dir, models) {
  manifest <- list()
  for (name in names(EXTRACTION_ERROR_FIXTURES)) {
    path <- file.path(dir, paste0(name, ".parquet"))
    if (!models && name == "errors") {
      write_contract_parquet(sprintf("SELECT * FROM read_parquet('%s') WHERE method = 'rules'", EXTRACTION_ERROR_FIXTURES[[name]]), path)
    } else {
      file.copy(EXTRACTION_ERROR_FIXTURES[[name]], path)
    }
    manifest[[paste0(name, "_sha256")]] <- coreutils_sha256(path)
  }
  jsonlite::write_json(manifest, file.path(dir, "manifest.json"), auto_unbox = TRUE)
}

test_that("kontrakty chyb odmítají chybějící sloupce, typy a nepovolené NULL", {
  for (name in names(EXTRACTION_ERROR_FIXTURES)) {
    columns <- switch(name, errors = EXTRACTION_ERRORS_COLUMNS,
                      expressions = EXTRACTION_ERROR_EXPRESSIONS_COLUMNS, cues = EXTRACTION_ERROR_CUES_COLUMNS)
    read <- switch(name, errors = read_extraction_errors,
                   expressions = read_extraction_error_expressions, cues = read_extraction_error_cues)
    expect_gt(nrow(read(EXTRACTION_ERROR_FIXTURES[[name]])), 0)
    for (field in names(columns)) {
      identifier <- sprintf('"%s"', field)
      wrong <- if (columns[[field]] == "BOOLEAN") "'wrong'::VARCHAR" else "TRUE"
      changes <- c(sprintf("EXCLUDE (%s)", identifier), sprintf("REPLACE (%s AS %s)", wrong, identifier))
      if (field != "layer") changes <- c(changes, sprintf("REPLACE (NULL::%s AS %s)", columns[[field]], identifier))
      for (change in changes) {
        path <- write_contract_parquet(sprintf("SELECT * %s FROM read_parquet('%s')", change, EXTRACTION_ERROR_FIXTURES[[name]]))
        withr::defer(unlink(path))
        expect_error(read(path), field)
      }
    }
  }
})

test_that("podíly T4 a všechny tabulky vzniknou i jen s pravidly", {
  errors <- read_extraction_errors(EXTRACTION_ERROR_FIXTURES[["errors"]])
  labels <- c(diagnoses = "Diagnózy", hospital_medications = "Léky", procedures = "Výkony")
  fn <- extraction_false_negatives_table(errors, labels)
  drugs <- fn[fn$Kategorie == "Léky" & fn$Cesta == "Pravidla", ]
  diagnoses <- fn[fn$Kategorie == "Diagnózy" & fn$Cesta == "Pravidla", ]
  expect_identical(drugs[["Výraz nenalezen (%)"]], "50,0")
  expect_identical(drugs[["Slot (%)"]], "50,0")
  expect_identical(diagnoses[["Asertace (%)"]], "100,0")
  fp <- extraction_false_positives_table(errors, labels)
  copd <- fp[fp$Kategorie == "Diagnózy" & fp$Cesta == "Pravidla" & fp$Nálezy == "Bez kódu", ]
  expect_identical(copd$Počet, "3")
  expect_identical(copd[["Nejistá (%)"]], "33,3")
  expect_identical(copd[["Jinde popřená (%)"]], "33,3")
  expressions <- extraction_error_expressions_table(read_extraction_error_expressions(EXTRACTION_ERROR_FIXTURES[["expressions"]]), labels)
  expect_identical(expressions$Výraz[expressions$Kategorie == "Diagnózy"], c("COPD", "atrial fibrillation", "diabetes"))
  cues <- extraction_error_cues_table(read_extraction_error_cues(EXTRACTION_ERROR_FIXTURES[["cues"]]))
  expect_identical(cues[["S kódem (%)"]][cues$Signál == "possible"], "50,0")
  expect_identical(cues[["Tvrzené s kódem (%)"]][cues$Signál == "possible"], "0,0")
  expect_identical(cues[["Tvrzené s kódem (%)"]][cues$Signál == "no"], "–")
  for (models in c(TRUE, FALSE)) {
    dir <- withr::local_tempdir()
    extraction_errors_chain(dir, models)
    paths <- write_extraction_errors_report(dir, file.path(dir, "out"), "../../../config/extraction_categories.json")
    outputs <- paste0("extraction-", c("false-negatives", "false-positives", "error-expressions", "error-cues"), ".tex")
    expect_setequal(basename(paths), c(outputs, paste0(outputs, ".meta.json")))
    expect_true(all(file.exists(paths)))
  }
})

test_that("prázdný výběr výrazů vrací prázdnou tabulku", {
  expressions <- read_extraction_error_expressions(EXTRACTION_ERROR_FIXTURES[["expressions"]])
  expressions$selected <- FALSE
  table <- extraction_error_expressions_table(expressions, c(diagnoses = "Diagnózy"))
  expect_equal(nrow(table), 0)
})

test_that("kategorie a obě cesty dodržují pořadí konfiguračních popisků", {
  errors <- read_extraction_errors(EXTRACTION_ERROR_FIXTURES[["errors"]])
  labels <- c(procedures = "Výkony", hospital_medications = "Léky", diagnoses = "Diagnózy")
  fn <- extraction_false_negatives_table(errors[nrow(errors):1, ], labels)
  expect_identical(fn$Kategorie, rep(c("Výkony", "Léky", "Diagnózy"), each = 2))
  expect_identical(fn$Cesta, rep(c("Pravidla", "Stanza"), 3))
  fp <- extraction_false_positives_table(errors[nrow(errors):1, ], labels)
  expect_identical(fp$Kategorie, rep(c("Výkony", "Léky", "Diagnózy"), each = 4))
  expect_identical(fp$Cesta, rep(rep(c("Pravidla", "Stanza"), each = 2), 3))
  expressions <- read_extraction_error_expressions(EXTRACTION_ERROR_FIXTURES[["expressions"]])
  table <- extraction_error_expressions_table(expressions, labels)
  expect_identical(table$Kategorie, c("Výkony", "Léky", rep("Diagnózy", 3)))
})
