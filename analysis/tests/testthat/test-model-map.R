test_that("kontrakty kvality a cen dvojic hlídají sloupce, typy i zakázaný NULL", {
  for (case in list(
    list(path = QUALITY_FIXTURE, columns = QUALITY_COLUMNS, nullable = QUALITY_NULLABLE, read = read_quality),
    list(path = COST_COMPARISONS_FIXTURE, columns = COST_COMPARISONS_COLUMNS,
         nullable = COST_COMPARISONS_NULLABLE, read = read_cost_comparisons)
  )) {
    expect_gt(nrow(case$read(case$path)), 0)
    for (field in names(case$columns)) {
      changes <- c(sprintf("EXCLUDE (%s)", field), sprintf("REPLACE (TRUE AS %s)", field))
      if (!field %in% case$nullable) {
        changes <- c(changes, sprintf("REPLACE (NULL::%s AS %s)", case$columns[[field]], field))
      }
      for (change in changes) {
        path <- write_contract_parquet(sprintf("SELECT * %s FROM read_parquet('%s')", change, case$path))
        withr::defer(unlink(path))
        expect_error(case$read(path), field)
      }
    }
  }
})

test_that("mapa zapíše pět výstupů se všemi vstupy a ručně zvolenými buňkami FX", {
  dir <- withr::local_tempdir()
  model_map_chain(dir)
  out <- file.path(dir, "out")
  result <- withVisible(write_model_map_report(dir, out, CANDIDATES_FIXTURE))
  outputs <- c("model-map.tex", "quality-diagnoses.tex", "model-differences.tex", "incremental-cost.tex", "model-differences.pdf")
  expect_false(result$visible)
  expect_setequal(basename(result$value), c(outputs, paste0(outputs, ".meta.json")))
  expect_true(all(file.exists(result$value)))
  input_names <- c("quality.parquet", "pareto.parquet", "cost_folds.parquet", "cost_comparisons.parquet", "quality_manifest.json")
  for (name in outputs) {
    sidecar <- jsonlite::fromJSON(file.path(out, paste0(name, ".meta.json")), simplifyVector = FALSE)
    expect_identical(sidecar$inputs, lapply(file.path(dir, input_names), function(path) {
      list(path = path, sha256 = coreutils_sha256(path))
    }))
    expect_length(sidecar$evaluation_manifests, 2)
  }
  map <- readLines(file.path(out, "model-map.tex"))
  for (cell in c("0,879 [0,877; 0,881]", "80,0 [78,0; 82,0]", "25,0", "–")) {
    expect_true(any(grepl(cell, map, fixed = TRUE)))
  }
  differences <- readLines(file.path(out, "model-differences.tex"))
  expect_true(any(grepl("+0,015 [+0,013; +0,017]", differences, fixed = TRUE)))
  costs <- readLines(file.path(out, "incremental-cost.tex"))
  for (cell in c("−18,4 [−21,4; −15,4]", "+0,250", "0,0125", "–", "0,00625")) {
    expect_true(any(grepl(cell, costs, fixed = TRUE)))
  }
  diagnoses <- readLines(file.path(out, "quality-diagnoses.tex"))
  expect_true(any(grepl("0,900 [0,890; 0,910]", diagnoses, fixed = TRUE)))
  table <- model_map_table(read_quality(file.path(dir, "quality.parquet")),
                           read_pareto(file.path(dir, "pareto.parquet")),
                           read_cost_folds(file.path(dir, "cost_folds.parquet")))
  expect_identical(table[["en-classical-strip"]][table$Vlastnost == "Zařízení inference"], "CPU")
  expect_identical(table[["en-classical-strip"]][table$Vlastnost == "Latence p95 na CPU (ms)"], "800")
})

test_that("mapa odmítne cizí manifest základny, změnu kvality a chybějící řádek", {
  for (corruption in c("baseline", "quality", "row")) {
    dir <- withr::local_tempdir()
    model_map_chain(dir)
    out <- file.path(dir, "out")
    if (corruption == "baseline") {
      path <- file.path(dir, "cost_comparisons.parquet")
      changed <- write_contract_parquet(sprintf(
        "SELECT * REPLACE ('%s' AS baseline_evaluation_manifest_sha256) FROM read_parquet('%s')",
        paste(rep("0", 64), collapse = ""), path))
      file.copy(changed, path, overwrite = TRUE)
      message <- "evaluation_manifest_sha256"
    } else if (corruption == "quality") {
      path <- file.path(dir, "quality.parquet")
      changed <- write_contract_parquet(sprintf("SELECT * REPLACE (estimate + 0.001 AS estimate) FROM read_parquet('%s')", path))
      file.copy(changed, path, overwrite = TRUE)
      message <- "quality_sha256"
    } else {
      path <- file.path(dir, "pareto.parquet")
      changed <- write_contract_parquet(sprintf("SELECT * FROM read_parquet('%s') WHERE row_id = 'en-classical'", path))
      file.copy(changed, path, overwrite = TRUE)
      message <- "row_id"
    }
    withr::defer(unlink(changed))
    expect_error(write_model_map_report(dir, out, CANDIDATES_FIXTURE), message)
    expect_false(dir.exists(out))
  }
})
