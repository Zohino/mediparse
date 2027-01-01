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
  quality <- read_quality(file.path(dir, "quality.parquet"))
  pareto <- read_pareto(file.path(dir, "pareto.parquet"))
  folds <- read_cost_folds(file.path(dir, "cost_folds.parquet"))
  table <- model_map_table(quality, pareto[is.na(pareto$ablation), ], folds[is.na(folds$ablation), ])
  expect_identical(table[["en-classical"]][match(
    c("Macro-F1 [95% interval]", "Micro-F1 [95% interval]", "FN na 1 000 zpráv [interval]", "FP na 1 000 zpráv [interval]",
      "CO₂ (g/mil. zpráv)", "CO₂ tréninku (kg)"), table$Vlastnost)],
    c("0,879 [0,877; 0,881]", "0,902 [0,900; 0,904]", "80,0 [78,0; 82,0]", "69,0 [67,0; 71,0]", "25,0", "0,547"))
  expect_identical(model_differences_table(quality), data.frame(
    Dvojice = "en-classical-strip − en-classical",
    `Δ macro-F1 [95% interval]` = "+0,015 [+0,013; +0,017]",
    `Rozsah foldů` = "+0,012; +0,018",
    `Δ FN na 1 000 zpráv [interval]` = "−10,0 [−12,0; −8,0]",
    `Δ FP na 1 000 zpráv [interval]` = "−8,4 [−10,4; −6,4]", check.names = FALSE
  ))
  expect_identical(pair_cost_table(quality, read_cost_comparisons(file.path(dir, "cost_comparisons.parquet"))), data.frame(
    Dvojice = "en-classical-strip − en-classical",
    `Δ neshody na 1 000 zpráv [interval]` = "−18,4 [−21,4; −15,4]",
    `Δ provoz (Kč/mil. zpráv)` = "+0,250",
    `Kč/1 000 odstr. neshod` = "0,0125", `Kč/1 000 odstr. FN` = "–",
    `Kč/1 000 odstr. FP` = "0,00625", check.names = FALSE
  ))
  for (name in outputs[grepl("\\.tex$", outputs)]) {
    expect_false(any(grepl("ablation", readLines(file.path(out, name)), fixed = TRUE)))
  }
  diagnoses <- readLines(file.path(out, "quality-diagnoses.tex"))
  expect_true(any(grepl("0,900 [0,890; 0,910]", diagnoses, fixed = TRUE)))
  expect_identical(table[["en-classical-strip"]][table$Vlastnost == "Zařízení inference"], "CPU")
  expect_identical(table[["en-classical-strip"]][table$Vlastnost == "Latence p95 na CPU (ms)"], "800")
})

test_that("mapa odmítne cizí manifest základny, změnu kvality a chybějící řádek", {
  for (corruption in c("baseline", "quality", "row", "pairs")) {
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
    } else if (corruption == "pairs") {
      path <- file.path(dir, "cost_comparisons.parquet")
      changed <- write_contract_parquet(sprintf(
        "SELECT * REPLACE (baseline_row_id AS row_id, row_id AS baseline_row_id, baseline_evaluation_manifest_sha256 AS evaluation_manifest_sha256, baseline_metrics_sha256 AS metrics_sha256, evaluation_manifest_sha256 AS baseline_evaluation_manifest_sha256, metrics_sha256 AS baseline_metrics_sha256) FROM read_parquet('%s')", path))
      file.copy(changed, path, overwrite = TRUE)
      message <- "dvojic"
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
