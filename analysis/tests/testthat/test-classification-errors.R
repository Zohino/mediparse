test_that("kontrakty chyb odmítnou chybějící sloupce, typy i NULL", {
  for (case in list(
    list(path = CLASSIFICATION_ERRORS_FIXTURE, columns = MENTION_ERRORS_COLUMNS, read = read_classification_errors),
    list(path = VARIANT_ERRORS_FIXTURE, columns = VARIANT_ERRORS_COLUMNS, read = read_variant_errors)
  )) {
    expect_gt(nrow(case$read(case$path)), 0)
    for (field in names(case$columns)) {
      for (change in c(sprintf("EXCLUDE (%s)", field), sprintf("REPLACE (TRUE AS %s)", field),
                       sprintf("REPLACE (NULL::%s AS %s)", case$columns[[field]], field))) {
        path <- write_contract_parquet(sprintf("SELECT * %s FROM read_parquet('%s')", change, case$path))
        withr::defer(unlink(path))
        expect_error(case$read(path), field)
      }
    }
  }
})

test_that("rozbor a normalizace zapíší šest výstupů se sidecary a buňkami FX", {
  dir <- withr::local_tempdir()
  classification_errors_chain(dir)
  mentions <- read_classification_errors(file.path(dir, "classification_errors.parquet"))
  variants <- read_variant_errors(file.path(dir, "variant_errors.parquet"))
  labels <- c(pneumonia = "Pneumonie")
  fp <- classification_errors_table(mentions, "en-classical", labels, "fp")
  expect_identical(fp, data.frame(
    Diagnóza = "Pneumonie", Model = "en-classical", FP = "4",
    `Bez zmínky (%)` = "25,0", `Popřená, cizí či podmíněná (%)` = "25,0",
    `Nejistá (%)` = "25,0", `Tvrzená (%)` = "25,0", `Přesnost (dolní–horní)` = "0,200–0,600",
    check.names = FALSE
  ))
  diagnoses <- unique(mentions$diagnosis)
  labels <- stats::setNames(diagnosis_labels(diagnoses, CANDIDATES_FIXTURE), diagnoses)
  variant <- variant_errors_table(variants, mentions, labels)
  pna <- variant[variant$Varianta == "PNA", ]
  rownames(pna) <- NULL
  expect_identical(pna, data.frame(
    Diagnóza = "Pneumonie", Varianta = "PNA", Zprávy = "2", `S kódem (%)` = "50,0",
    `S kódem u tvrzených (%)` = "66,7", `FP s` = "1", `FP bez` = "0",
    `FN s` = "1", `FN bez` = "1", check.names = FALSE
  ))
  zero <- variant[variant$Zprávy == "0", ]
  expect_gt(nrow(zero), 0)
  expect_true(all(zero[["S kódem (%)"]] == "–"))
  out <- file.path(dir, "out")
  result <- c(write_classification_errors_report(dir, out, CANDIDATES_FIXTURE),
              write_normalization_report(dir, out, CANDIDATES_FIXTURE))
  outputs <- c("false-positives.tex", "false-negatives.tex", "true-positives.tex", "variant-errors.tex",
               "normalization-effect.tex", "normalization-effect.pdf")
  expect_setequal(basename(result), c(outputs, paste0(outputs, ".meta.json")))
  expect_true(all(file.exists(result)))
  for (name in outputs) {
    sidecar <- jsonlite::fromJSON(file.path(out, paste0(name, ".meta.json")), simplifyVector = FALSE)
    expected <- if (startsWith(name, "normalization")) {
      c("normalization_quality.parquet", "normalization_quality_manifest.json")
    } else {
      c("classification_errors.parquet", "variant_errors.parquet", "quality.parquet",
        "classification_errors_manifest.json", "quality_manifest.json")
    }
    expected_paths <- c(file.path(dir, expected), CANDIDATES_FIXTURE)
    expect_identical(sidecar$inputs, lapply(expected_paths, function(path) {
      list(path = path, sha256 = coreutils_sha256(path))
    }))
    expect_length(sidecar$evaluation_manifests, if (startsWith(name, "normalization")) 3 else 2)
  }
  for (name in outputs[1:3]) {
    expect_false(any(grepl("novariants", readLines(file.path(out, name)), fixed = TRUE)))
  }
})

test_that("cizí otisk rozboru i normalizace zabrání exportu", {
  for (field in c("mentions_sha256", "variants_sha256", "quality_sha256", "normalization")) {
    dir <- withr::local_tempdir()
    classification_errors_chain(dir)
    manifest <- switch(field, quality_sha256 = "quality", normalization = "normalization_quality",
                       "classification_errors")
    key <- if (field == "normalization") "quality_sha256" else field
    change_json(file.path(dir, paste0(manifest, "_manifest.json")), function(value) {
      value[[key]] <- paste(rep("0", 64), collapse = "")
      value
    })
    write <- if (field == "normalization") write_normalization_report else write_classification_errors_report
    out <- file.path(dir, "out")
    expect_error(write(dir, out, CANDIDATES_FIXTURE), key)
    expect_false(dir.exists(out))
  }
})

test_that("neúplné množiny modelů zabrání tabulkám i při platných otiscích", {
  for (missing in c("main", "novariants")) {
    dir <- withr::local_tempdir()
    classification_errors_chain(dir)
    if (missing == "main") {
      path <- file.path(dir, "quality.parquet")
      row <- chain_runs(dir)
      row <- row[row$row_id == "en-classical-strip", ][1, ]
      query <- sprintf(
        "SELECT * FROM read_parquet('%s') UNION ALL SELECT * REPLACE ('en-classical-strip' AS row_id, '%s' AS evaluation_manifest_sha256, '%s' AS metrics_sha256) FROM read_parquet('%s')",
        path, row$evaluation_manifest_sha256, row$metrics_sha256, path)
      manifest <- "quality_manifest.json"
      field <- "quality_sha256"
    } else {
      path <- file.path(dir, "variant_errors.parquet")
      query <- sprintf("SELECT * FROM read_parquet('%s') WHERE row_id <> 'en-classical-novariants'", path)
      manifest <- "classification_errors_manifest.json"
      field <- "variants_sha256"
    }
    changed <- write_contract_parquet(query)
    withr::defer(unlink(changed))
    file.copy(changed, path, overwrite = TRUE)
    change_json(file.path(dir, manifest), function(value) {
      value[[field]] <- coreutils_sha256(path)
      value
    })
    out <- file.path(dir, "out")
    expect_error(write_classification_errors_report(dir, out, CANDIDATES_FIXTURE), "row_id")
    expect_false(dir.exists(out))
  }
})
