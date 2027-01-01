test_that("kontrakty kalibrace odmítnou chybějící sloupec, typ i NULL", {
  for (case in list(
    list(path = CALIBRATION_FIXTURE, columns = CALIBRATION_COLUMNS, read = read_calibration),
    list(path = CALIBRATION_BINS_FIXTURE, columns = CALIBRATION_BINS_COLUMNS, read = read_calibration_bins)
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

test_that("kalibrace exportuje tabulku i graf se sidecary a ruční buňkou", {
  dir <- withr::local_tempdir()
  calibration_chain(dir)
  out <- file.path(dir, "out")
  result <- withVisible(write_calibration_report(dir, out, CANDIDATES_FIXTURE))
  outputs <- c("calibration.tex", "calibration.pdf")
  expect_false(result$visible)
  expect_setequal(basename(result$value), c(outputs, paste0(outputs, ".meta.json")))
  expect_true(all(file.exists(result$value)))
  inputs <- file.path(dir, c("calibration.parquet", "calibration_bins.parquet", "calibration_manifest.json"))
  for (name in outputs) {
    sidecar <- jsonlite::fromJSON(file.path(out, paste0(name, ".meta.json")), simplifyVector = FALSE)
    expect_identical(sidecar$inputs, lapply(inputs, function(path) list(path = path, sha256 = coreutils_sha256(path))))
    expect_length(sidecar$evaluation_manifests, 2)
  }
  data <- read_calibration(inputs[1])
  labels <- stats::setNames(diagnosis_labels(unique(data$diagnosis), CANDIDATES_FIXTURE), unique(data$diagnosis))
  table <- calibration_table(data, labels)
  expect_identical(table[["Brier (průměr ± SD)"]][1], "0,110 ± 0,141")
  expect_identical(table[["Brier (průměr ± SD)"]][2], "0,0900 ± 0,0100")
  expect_identical(table$Převod[1:2], c("Plattův", "izotonický"))
  expect_identical(table$Model[2], "")
  expect_identical(table$Model[5], "en-classical")
})

test_that("kalibrace odmítne cizí otisky obou tabulek i evaluace před exportem", {
  for (corruption in c("calibration", "bins", "evaluation")) {
    dir <- withr::local_tempdir()
    calibration_chain(dir)
    out <- file.path(dir, "out")
    if (corruption == "evaluation") {
      change_json(file.path(dir, "en-classical", "evaluation_manifest.json"), function(value) {
        value$metrics_sha256 <- paste(rep("0", 64), collapse = "")
        value
      })
      message <- "evaluation_manifest_sha256"
    } else {
      field <- if (corruption == "calibration") "calibration_sha256" else "bins_sha256"
      change_json(file.path(dir, "calibration_manifest.json"), function(value) {
        value[[field]] <- paste(rep("0", 64), collapse = "")
        value
      })
      message <- field
    }
    expect_error(write_calibration_report(dir, out, CANDIDATES_FIXTURE), message)
    expect_false(dir.exists(out))
  }
})
