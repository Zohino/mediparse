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
