EXTRACTION_FIXTURES <- stats::setNames(
  file.path("../../../tests/fixtures/contracts", paste0("extraction_", c("summary", "entities", "overlaps"), ".parquet")),
  c("summary", "entities", "overlaps")
)
CATEGORIES_FIXTURE <- "../../../config/extraction_categories.json"

extraction_chain <- function(dir, models = TRUE) {
  for (name in names(EXTRACTION_FIXTURES)) {
    path <- file.path(dir, paste0(name, ".parquet"))
    if (models) {
      file.copy(EXTRACTION_FIXTURES[[name]], path)
    } else {
      query <- if (name == "overlaps") {
        sprintf("SELECT scope, category, replace(methods, '+stanza-i2b2', '') AS methods, coded, sum(pairs)::BIGINT AS pairs FROM read_parquet('%s') GROUP BY ALL", EXTRACTION_FIXTURES[[name]])
      } else {
        sprintf("SELECT * FROM read_parquet('%s') WHERE method = 'rules'", EXTRACTION_FIXTURES[[name]])
      }
      write_contract_parquet(query, path)
    }
  }
  manifest <- list()
  for (name in names(EXTRACTION_FIXTURES)) {
    manifest[[paste0(name, "_sha256")]] <- coreutils_sha256(file.path(dir, paste0(name, ".parquet")))
  }
  jsonlite::write_json(manifest, file.path(dir, "manifest.json"), auto_unbox = TRUE)
}

test_that("tři kontrakty extrakce odmítají chybějící sloupce, typy a nepovolené NULL", {
  for (name in names(EXTRACTION_FIXTURES)) {
    columns <- switch(name, summary = EXTRACTION_SUMMARY_COLUMNS, entities = EXTRACTION_ENTITIES_COLUMNS,
                      overlaps = EXTRACTION_OVERLAPS_COLUMNS)
    nullable <- if (name == "overlaps") "coded" else EXTRACTION_NULLABLE
    read <- switch(name, summary = read_extraction_summary, entities = read_extraction_entities,
                   overlaps = read_extraction_overlaps)
    expect_gt(nrow(read(EXTRACTION_FIXTURES[[name]])), 0)
    for (field in names(columns)) {
      identifier <- sprintf('"%s"', field)
      wrong <- if (columns[[field]] == "BOOLEAN") "'wrong'::VARCHAR" else "TRUE"
      changes <- c(sprintf("EXCLUDE (%s)", identifier), sprintf("REPLACE (%s AS %s)", wrong, identifier))
      if (!field %in% nullable) changes <- c(changes, sprintf("REPLACE (NULL::%s AS %s)", columns[[field]], identifier))
      for (change in changes) {
        path <- write_contract_parquet(sprintf("SELECT * %s FROM read_parquet('%s')", change, EXTRACTION_FIXTURES[[name]]))
        withr::defer(unlink(path))
        expect_error(read(path), field)
      }
    }
  }
})

test_that("shoda má buňky T3 a čtyři tabulky vzniknou i bez modelových cest", {
  summary <- read_extraction_summary(EXTRACTION_FIXTURES[["summary"]])
  labels <- c(diagnoses = "Diagnózy")
  table <- extraction_agreement_table(summary, labels)
  rules <- table[table$Cesta == "Pravidla", ]
  expect_identical(rules[["Přesnost vybrané"]], "0,700")
  expect_identical(rules[["F1 všechny"]], "0,583")
  for (models in c(TRUE, FALSE)) {
    dir <- withr::local_tempdir()
    extraction_chain(dir, models)
    out <- file.path(dir, "out")
    paths <- write_extraction_report(dir, out, CATEGORIES_FIXTURE, CANDIDATES_FIXTURE)
    outputs <- paste0("extraction-", c("agreement", "diagnoses", "overlaps", "sensitivity"), ".tex")
    expect_setequal(basename(paths), c(outputs, paste0(outputs, ".meta.json")))
    expect_true(all(file.exists(paths)))
    for (name in outputs) {
      sidecar <- jsonlite::fromJSON(file.path(out, paste0(name, ".meta.json")), simplifyVector = FALSE)
      expect_length(sidecar$evaluation_manifests, 0)
      expect_identical(sidecar$inputs, lapply(c(file.path(dir, c("summary.parquet", "entities.parquet", "overlaps.parquet", "manifest.json")),
                                              CATEGORIES_FIXTURE, CANDIDATES_FIXTURE), function(path) {
        list(path = path, sha256 = coreutils_sha256(path))
      }))
    }
    if (!models) expect_false(any(grepl("Stanza", readLines(file.path(out, outputs[1])), fixed = TRUE)))
  }
})

test_that("změněný parquet kterékoli tabulky zabrání exportu", {
  for (name in names(EXTRACTION_FIXTURES)) {
    dir <- withr::local_tempdir()
    extraction_chain(dir)
    path <- file.path(dir, paste0(name, ".parquet"))
    con <- file(path, "ab")
    writeBin(charToRaw("changed"), con)
    close(con)
    out <- file.path(dir, "out")
    expect_error(write_extraction_report(dir, out, CATEGORIES_FIXTURE, CANDIDATES_FIXTURE), paste0(name, "_sha256"))
    expect_false(dir.exists(out))
  }
})

test_that("tabulky seskupují kategorie, diagnózy, cesty a varianty v deklarovaném pořadí", {
  summary <- read_extraction_summary(EXTRACTION_FIXTURES[["summary"]])
  summary <- rbind(transform(summary, category = "symptoms"), summary)
  labels <- c(diagnoses = "Diagnózy", symptoms = "Symptomy")
  agreement <- extraction_agreement_table(summary, labels)
  expect_identical(agreement$Kategorie, rep(unname(labels), each = 2))
  expect_identical(agreement$Cesta, rep(c("Pravidla", "Stanza"), 2))
  sensitivity <- extraction_sensitivity_table(summary, labels)
  expect_identical(sensitivity$Kategorie, rep(unname(labels), each = 4))
  expect_identical(sensitivity$Varianta, rep(c("Hlavní", "Jen tvrzené", "ICD-9", "ICD-10"), 2))
  entities <- read_extraction_entities(EXTRACTION_FIXTURES[["entities"]])
  entities <- entities[entities$entity %in% c("diabetes", "copd"), ]
  diagnoses <- extraction_diagnoses_table(entities, c(diabetes = "Diabetes", copd = "COPD"))
  expect_identical(diagnoses$Diagnóza, rep(c("Diabetes", "COPD"), each = 2))
  expect_identical(diagnoses$Cesta, rep(c("Pravidla", "Stanza"), 2))
  overlaps <- read_extraction_overlaps(EXTRACTION_FIXTURES[["overlaps"]])
  overlaps <- rbind(transform(overlaps, category = "symptoms"), overlaps)
  table <- extraction_overlaps_table(overlaps, labels)
  expect_identical(table$Kategorie, rep(unname(labels), each = 3))
  expect_identical(table$Skupina, rep(c("Pravidla", "Pravidla + Stanza", "Jen v tabulce"), 2))
  groups <- data.frame(scope = "selected", category = "diagnoses", methods = c(
    "rules+stanza-i2b2+clinical-mobilebert", "rules+clinical-mobilebert", "", "rules", "rules+stanza-i2b2"
  ), coded = c(FALSE, FALSE, TRUE, FALSE, FALSE), pairs = 1)
  expect_identical(extraction_overlaps_table(groups, labels)$Skupina, c(
    "Pravidla", "Pravidla + Stanza", "Pravidla + ClinicalMobileBERT",
    "Pravidla + Stanza + ClinicalMobileBERT", "Jen v tabulce"
  ))
})

test_that("průniky vybraných entit mají ručně určené podíly T3", {
  overlaps <- read_extraction_overlaps(EXTRACTION_FIXTURES[["overlaps"]])
  table <- extraction_overlaps_table(overlaps, c(diagnoses = "Diagnózy"))
  rownames(table) <- NULL
  expect_identical(table, data.frame(
    Kategorie = rep("Diagnózy", 3),
    Skupina = c("Pravidla", "Pravidla + Stanza", "Jen v tabulce"),
    Dvojice = c("3", "7", "3"), `Z nálezů pravidel (%)` = c("30,0", "70,0", "–"),
    `S kódem (%)` = c("0,0", "100,0", "–"), check.names = FALSE
  ))
})
