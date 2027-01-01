RUN_MANIFEST_FIXTURE <- "../../../tests/fixtures/contracts/run_manifest.json"
EVALUATION_MANIFEST_FIXTURE <- "../../../tests/fixtures/contracts/evaluation_manifest.json"
CANDIDATES_FIXTURE <- "../../../config/diagnosis_candidates.json"

coreutils_sha256 <- function(path) {
  strsplit(system2("sha256sum", shQuote(path), stdout = TRUE), " +")[[1]][1]
}

refresh_runs <- function(dir) {
  rows <- unique(read_runs(RUNS_FIXTURE)$row_id)
  cases <- function(file) paste(vapply(rows, function(row) {
    sprintf("WHEN row_id = '%s' THEN '%s'", row,
            coreutils_sha256(file.path(dir, row, file)))
  }, character(1)), collapse = " ")
  write_contract_parquet(sprintf(
    "SELECT * REPLACE (CASE %s END AS evaluation_manifest_sha256, CASE %s END AS metrics_sha256) FROM read_parquet('%s')",
    cases("evaluation_manifest.json"), cases("metrics.parquet"), RUNS_FIXTURE
  ), file.path(dir, "runs.parquet"))
  invisible(dir)
}

runs_chain <- function(dir) {
  for (row in unique(read_runs(RUNS_FIXTURE)$row_id)) {
    row_dir <- file.path(dir, row)
    dir.create(row_dir, recursive = TRUE)
    metrics_path <- file.path(row_dir, "metrics.parquet")
    write_contract_parquet(sprintf(
      "SELECT row_id, diagnosis, test_notes, test_positives, precision, recall, f1, accuracy, roc_auc_mean, roc_auc_sd, pr_auc_mean, pr_auc_sd FROM read_parquet('%s') WHERE row_id = '%s'",
      RUNS_FIXTURE, row
    ), metrics_path)
    evaluation <- jsonlite::fromJSON(EVALUATION_MANIFEST_FIXTURE, simplifyVector = FALSE)
    evaluation$row_id <- row
    evaluation$metrics_sha256 <- coreutils_sha256(metrics_path)
    for (k in 0:1) {
      training <- jsonlite::fromJSON(RUN_MANIFEST_FIXTURE, simplifyVector = FALSE)
      training$row_id <- row
      training$fold <- k
      training_path <- file.path(row_dir, paste0("fold-", k), "run_manifest.json")
      dir.create(dirname(training_path))
      jsonlite::write_json(training, training_path, auto_unbox = TRUE)
      evaluation$folds[[k + 1L]]$training_manifest_sha256 <- coreutils_sha256(training_path)
    }
    jsonlite::write_json(evaluation, file.path(row_dir, "evaluation_manifest.json"), auto_unbox = TRUE)
  }
  refresh_runs(dir)
}

chain_runs <- function(dir) read_runs(file.path(dir, "runs.parquet"))

change_json <- function(path, change) {
  value <- jsonlite::fromJSON(path, simplifyVector = FALSE)
  jsonlite::write_json(change(value), path, auto_unbox = TRUE)
}


PARETO_FIXTURE <- "../../../tests/fixtures/contracts/pareto.parquet"
COST_FOLDS_FIXTURE <- "../../../tests/fixtures/contracts/cost_folds.parquet"

measurement_chain <- function(dir, name, fixture) {
  runs_chain(dir)
  remap_run_fixture(dir, name, fixture)
}

remap_run_fixture <- function(dir, name, fixture) {
  runs <- chain_runs(dir)
  rows <- unique(runs$row_id)
  cases <- vapply(seq_along(rows), function(k) {
    values <- runs[runs$row_id == rows[k], , drop = FALSE][1, ]
    sprintf("SELECT * REPLACE ('%s' AS row_id, '%s' AS evaluation_manifest_sha256, '%s' AS metrics_sha256) FROM read_parquet('%s') WHERE row_id = '%s'",
            rows[k], values$evaluation_manifest_sha256, values$metrics_sha256,
            fixture, c("smoketest", "other")[k])
  }, character(1))
  write_contract_parquet(paste(cases, collapse = " UNION ALL "), file.path(dir, paste0(name, ".parquet")))
}

pareto_chain <- function(dir) measurement_chain(dir, "pareto", PARETO_FIXTURE)
cost_folds_chain <- function(dir) measurement_chain(dir, "cost_folds", COST_FOLDS_FIXTURE)

QUALITY_FIXTURE <- "../../../tests/fixtures/contracts/quality.parquet"
COST_COMPARISONS_FIXTURE <- "../../../tests/fixtures/contracts/cost_comparisons.parquet"

model_map_chain <- function(dir) {
  runs_chain(dir)
  runs <- chain_runs(dir)
  row_ids <- unique(runs$row_id)
  originals <- c("smoketest", "other")
  mapped <- function(column, values) {
    paste0("CASE ", column, " ", paste(vapply(seq_along(originals), function(k) {
      sprintf("WHEN '%s' THEN '%s'", originals[k], values[k])
    }, character(1)), collapse = " "), " END")
  }
  hashes <- function(field) vapply(row_ids, function(row) {
    runs[runs$row_id == row, field][1]
  }, character(1))
  fixtures <- c(quality = QUALITY_FIXTURE, pareto = PARETO_FIXTURE,
                 cost_folds = COST_FOLDS_FIXTURE, cost_comparisons = COST_COMPARISONS_FIXTURE)
  for (name in names(fixtures)) {
    replacements <- c(
      paste(mapped("row_id", row_ids), "AS row_id"),
      paste(mapped("row_id", hashes("evaluation_manifest_sha256")), "AS evaluation_manifest_sha256"),
      paste(mapped("row_id", hashes("metrics_sha256")), "AS metrics_sha256")
    )
    if (name %in% c("pareto", "cost_folds")) {
      replacements <- c(replacements, "NULL::VARCHAR AS ablation")
    } else {
      replacements <- c(replacements, paste(mapped("baseline_row_id", row_ids), "AS baseline_row_id"))
    }
    if (name == "cost_comparisons") {
      replacements <- c(replacements,
        paste(mapped("baseline_row_id", hashes("evaluation_manifest_sha256")), "AS baseline_evaluation_manifest_sha256"),
        paste(mapped("baseline_row_id", hashes("metrics_sha256")), "AS baseline_metrics_sha256"))
    }
    write_contract_parquet(sprintf("SELECT * REPLACE (%s) FROM read_parquet('%s')",
                                   paste(replacements, collapse = ", "), fixtures[[name]]),
                            file.path(dir, paste0(name, ".parquet")))
  }
  for (name in c("pareto", "cost_folds")) {
    path <- file.path(dir, paste0(name, ".parquet"))
    augmented <- write_contract_parquet(sprintf(
      "SELECT * FROM read_parquet('%s') UNION ALL SELECT * REPLACE ('ablation' AS row_id, 'strip' AS ablation) FROM read_parquet('%s') WHERE row_id = 'en-classical'",
      path, path))
    file.copy(augmented, path, overwrite = TRUE)
    unlink(augmented)
  }
  evaluation <- jsonlite::fromJSON(EVALUATION_MANIFEST_FIXTURE, simplifyVector = FALSE)
  manifest <- list(
    bootstrap = list(resamples = 2000L, confidence = 0.95, seed = 0L),
    bootstrap_sha256 = coreutils_sha256("../../../config/quality_intervals.json"),
    dataset_sha256 = evaluation$dataset_sha256, split_sha256 = evaluation$split_sha256,
    evaluation_manifests = as.list(stats::setNames(hashes("evaluation_manifest_sha256"), row_ids)),
    quality_sha256 = coreutils_sha256(file.path(dir, "quality.parquet")),
    environment = evaluation$environment
  )
  jsonlite::write_json(manifest, file.path(dir, "quality_manifest.json"), auto_unbox = TRUE)
  invisible(dir)
}

FEATURE_IMPORTANCE_FIXTURE <- "../../../tests/fixtures/contracts/feature_importance.parquet"

feature_importance_chain <- function(dir) {
  runs_chain(dir)
  row_id <- "en-classical"
  row <- chain_runs(dir)
  row <- row[row$row_id == row_id, ][1, ]
  row_dir <- file.path(dir, row_id)
  path <- file.path(row_dir, "feature_importance.parquet")
  write_contract_parquet(sprintf(
    "SELECT * REPLACE ('%s' AS evaluation_manifest_sha256, '%s' AS metrics_sha256) FROM read_parquet('%s')",
    row$evaluation_manifest_sha256, row$metrics_sha256, FEATURE_IMPORTANCE_FIXTURE), path)
  evaluation <- jsonlite::fromJSON(file.path(row_dir, "evaluation_manifest.json"), simplifyVector = FALSE)
  manifest <- list(
    row_id = row_id, top_features = 15L, candidate_features = 1000L,
    evaluation_manifest_sha256 = row$evaluation_manifest_sha256,
    dataset_sha256 = row$dataset_sha256, split_sha256 = row$split_sha256,
    lemmas_sha256 = NULL,
    model_files_sha256 = as.list(rep(paste(rep("a", 64), collapse = ""), 2)),
    importance_sha256 = coreutils_sha256(path), environment = evaluation$environment
  )
  jsonlite::write_json(manifest, file.path(row_dir, "feature_importance_manifest.json"), auto_unbox = TRUE)
  invisible(dir)
}

CLASSIFICATION_ERRORS_FIXTURE <- "../../../tests/fixtures/contracts/classification_errors.parquet"
VARIANT_ERRORS_FIXTURE <- "../../../tests/fixtures/contracts/variant_errors.parquet"

copy_evaluation_row <- function(dir, row_id) {
  source <- file.path(dir, "en-classical")
  destination <- file.path(dir, row_id)
  dir.create(destination)
  file.copy(list.files(source, full.names = TRUE), destination, recursive = TRUE)
  metrics <- file.path(destination, "metrics.parquet")
  changed <- write_contract_parquet(sprintf(
    "SELECT * REPLACE ('%s' AS row_id) FROM read_parquet('%s')", row_id, metrics))
  file.copy(changed, metrics, overwrite = TRUE)
  unlink(changed)
  evaluation_path <- file.path(destination, "evaluation_manifest.json")
  evaluation <- jsonlite::fromJSON(evaluation_path, simplifyVector = FALSE)
  evaluation$row_id <- row_id
  evaluation$metrics_sha256 <- coreutils_sha256(metrics)
  for (k in seq_along(evaluation$folds)) {
    path <- file.path(destination, paste0("fold-", k - 1L), "run_manifest.json")
    change_json(path, function(value) { value$row_id <- row_id; value })
    evaluation$folds[[k]]$training_manifest_sha256 <- coreutils_sha256(path)
  }
  jsonlite::write_json(evaluation, evaluation_path, auto_unbox = TRUE)
}

classification_errors_chain <- function(dir) {
  runs_chain(dir)
  rows <- c("en-classical-nonorm", "en-classical-novariants", "en-classical")
  for (row in rows[1:2]) copy_evaluation_row(dir, row)
  lineage_query <- function(fixture, row, baseline = NULL, condition = "TRUE") {
    evaluation <- jsonlite::fromJSON(file.path(dir, row, "evaluation_manifest.json"), simplifyVector = FALSE)
    replacements <- c(
      sprintf("'%s' AS row_id", row),
      sprintf("'%s' AS evaluation_manifest_sha256", coreutils_sha256(file.path(dir, row, "evaluation_manifest.json"))),
      sprintf("'%s' AS metrics_sha256", evaluation$metrics_sha256),
      sprintf("'%s' AS dataset_sha256", evaluation$dataset_sha256),
      sprintf("'%s' AS split_sha256", evaluation$split_sha256)
    )
    if (!is.null(baseline)) replacements <- c(replacements, sprintf("%s AS baseline_row_id", baseline))
    sprintf("SELECT * REPLACE (%s) FROM read_parquet('%s') WHERE %s",
            paste(replacements, collapse = ", "), fixture, condition)
  }
  quality_path <- file.path(dir, "quality.parquet")
  write_contract_parquet(lineage_query(QUALITY_FIXTURE, "en-classical", "NULL::VARCHAR",
                                     "row_id = 'smoketest' AND baseline_row_id IS NULL"), quality_path)
  queries <- vapply(rows, function(row) {
    lineage_query(quality_path, row, "NULL::VARCHAR")
  }, character(1))
  for (pair in list(c(rows[1], rows[2]), c(rows[1], rows[3]), c(rows[2], rows[3]))) {
    queries <- c(queries, lineage_query(quality_path, pair[2], sprintf("'%s'", pair[1])))
  }
  write_contract_parquet(paste(queries, collapse = " UNION ALL "), file.path(dir, "normalization_quality.parquet"))
  for (name in c("classification_errors", "variant_errors")) {
    fixture <- if (name == "classification_errors") CLASSIFICATION_ERRORS_FIXTURE else VARIANT_ERRORS_FIXTURE
    queries <- vapply(rows[2:3], function(row) {
      lineage_query(fixture, row, condition = sprintf("row_id = '%s'", row))
    }, character(1))
    write_contract_parquet(paste(queries, collapse = " UNION ALL "), file.path(dir, paste0(name, ".parquet")))
  }
  manifest <- list(
    mentions_sha256 = coreutils_sha256(file.path(dir, "classification_errors.parquet")),
    variants_sha256 = coreutils_sha256(file.path(dir, "variant_errors.parquet"))
  )
  jsonlite::write_json(manifest, file.path(dir, "classification_errors_manifest.json"), auto_unbox = TRUE)
  for (name in c("quality", "normalization_quality")) {
    jsonlite::write_json(list(quality_sha256 = coreutils_sha256(file.path(dir, paste0(name, ".parquet")))),
                         file.path(dir, paste0(name, "_manifest.json")), auto_unbox = TRUE)
  }
  invisible(dir)
}


CALIBRATION_FIXTURE <- "../../../tests/fixtures/contracts/calibration.parquet"
CALIBRATION_BINS_FIXTURE <- "../../../tests/fixtures/contracts/calibration_bins.parquet"

calibration_chain <- function(dir) {
  runs_chain(dir)
  remap_run_fixture(dir, "calibration", CALIBRATION_FIXTURE)
  remap_run_fixture(dir, "calibration_bins", CALIBRATION_BINS_FIXTURE)
  evaluation <- jsonlite::fromJSON(EVALUATION_MANIFEST_FIXTURE, simplifyVector = FALSE)
  runs <- chain_runs(dir)
  rows <- unique(runs$row_id)
  manifests <- lapply(rows, function(row) coreutils_sha256(file.path(dir, row, "evaluation_manifest.json")))
  names(manifests) <- rows
  manifest <- list(
    bins = 15L, dataset_sha256 = evaluation$dataset_sha256, split_sha256 = evaluation$split_sha256,
    plan_sha256 = coreutils_sha256("../../../config/calibration.json"),
    validation_brier = list(platt = c(0.12, 0.12), isotonic = c(0.10, 0.10)),
    primary_method = "isotonic",
    evaluation_manifests = manifests,
    validation_manifests = stats::setNames(lapply(rows, function(row) rep(coreutils_sha256(
      file.path(dir, row, "fold-0", "run_manifest.json")), 2)), rows),
    calibration_sha256 = coreutils_sha256(file.path(dir, "calibration.parquet")),
    bins_sha256 = coreutils_sha256(file.path(dir, "calibration_bins.parquet")),
    environment = evaluation$environment
  )
  jsonlite::write_json(manifest, file.path(dir, "calibration_manifest.json"), auto_unbox = TRUE)
  invisible(dir)
}
