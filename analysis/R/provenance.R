is_single_string <- function(x) {
  is.character(x) && length(x) == 1L && !is.na(x) && nzchar(x)
}

ensure_manifest_strings <- function(manifest, fields, path) {
  for (field in fields) {
    value <- if (is.list(manifest)) manifest[[field]] else NULL
    if (!is_single_string(value)) {
      stop(sprintf("Soubor %s: %s musí být jeden neprázdný řetězec.", path, field))
    }
  }
}

ensure_digest <- function(path, expected, field) {
  if (!identical(unname(tools::sha256sum(path)), expected)) {
    stop(sprintf("Soubor %s: %s neodpovídá otisku.", path, field))
  }
}

ensure_manifest_digest <- function(manifest_path, field, path) {
  manifest <- jsonlite::fromJSON(manifest_path, simplifyVector = FALSE)
  ensure_manifest_strings(manifest, field, manifest_path)
  ensure_digest(path, manifest[[field]], field)
}

ensure_evaluation_rows <- function(runs, evaluation, evaluation_path, metrics_path) {
  shared <- c("row_id", "metrics_sha256", "dataset_sha256", "split_sha256")
  ensure_manifest_strings(evaluation, shared, evaluation_path)
  for (i in seq_len(nrow(runs))) {
    ensure_digest(evaluation_path, runs$evaluation_manifest_sha256[[i]], "evaluation_manifest_sha256")
    ensure_digest(metrics_path, runs$metrics_sha256[[i]], "metrics_sha256")
    for (field in shared) {
      if (!identical(evaluation[[field]], runs[[field]][[i]])) {
        stop(sprintf("Soubor %s: %s neodpovídá tabulce běhů.", evaluation_path, field))
      }
    }
  }
}

ensure_fold_training <- function(fold, evaluation, training_path, evaluation_path) {
  ensure_manifest_strings(fold, c("training_manifest_sha256", "predictions_sha256"), evaluation_path)
  ensure_digest(training_path, fold$training_manifest_sha256, "training_manifest_sha256")
  training <- jsonlite::fromJSON(training_path, simplifyVector = FALSE)
  expected <- c(evaluation[c("row_id", "dataset_sha256", "split_sha256")],
                fold[c("fold", "predictions_sha256")])
  for (field in names(expected)) {
    if (!identical(training[[field]], expected[[field]])) {
      stop(sprintf("Soubor %s: %s neodpovídá manifestu evaluace.", training_path, field))
    }
  }
}

ensure_runs_lineage <- function(runs, experiment_dir) {
  for (field in c("dataset_sha256", "split_sha256")) {
    if (length(unique(runs[[field]])) != 1L) {
      stop(sprintf("Tabulka běhů musí mít právě jeden %s.", field))
    }
  }
  evaluations <- character()
  for (row_id in unique(runs$row_id)) {
    # Cesty jsou konvence train_model a evaluate_model v workflow/rules/experiment.smk.
    row_dir <- file.path(experiment_dir, row_id)
    evaluation_path <- file.path(row_dir, "evaluation_manifest.json")
    metrics_path <- file.path(row_dir, "metrics.parquet")
    evaluation <- jsonlite::fromJSON(evaluation_path, simplifyVector = FALSE)
    ensure_evaluation_rows(runs[runs$row_id == row_id, , drop = FALSE], evaluation,
                           evaluation_path, metrics_path)
    folds <- evaluation$folds
    if (!is.list(folds) || length(folds) < 2L) {
      stop(sprintf("Soubor %s: folds musí mít aspoň dva foldy.", evaluation_path))
    }
    for (k in seq_along(folds)) {
      fold <- folds[[k]]
      if (!identical(fold$fold, k - 1L)) {
        stop(sprintf("Soubor %s: fold musí být v pořadí od nuly.", evaluation_path))
      }
      training_path <- file.path(row_dir, paste0("fold-", k - 1L), "run_manifest.json")
      ensure_fold_training(fold, evaluation, training_path, evaluation_path)
    }
    evaluations <- c(evaluations, evaluation_path)
  }
  evaluations
}

write_sidecar <- function(output, inputs, evaluations) {
  path <- paste0(output, ".meta.json")
  provenance <- list(
    inputs = lapply(inputs, function(input) {
      list(path = input, sha256 = unname(tools::sha256sum(input)))
    }),
    evaluation_manifests = lapply(evaluations, function(evaluation) {
      list(path = evaluation, sha256 = unname(tools::sha256sum(evaluation)))
    })
  )
  jsonlite::write_json(provenance, path, auto_unbox = TRUE, pretty = TRUE)
  invisible(path)
}


export_with_sidecars <- function(outputs, input_paths, evaluations, export) {
  sidecars <- paste0(outputs, ".meta.json")
  # Starý sidecar by při selhání exportu nepravdivě popisoval nový soubor.
  unlink(c(outputs, sidecars))
  dir.create(dirname(outputs[[1]]), recursive = TRUE, showWarnings = FALSE)
  export()
  for (output in outputs) write_sidecar(output, input_paths, evaluations)
  # Rscript nesmí vypsáním ggplotu otevřít výchozí pdf() bez písma práce.
  invisible(c(outputs, sidecars))
}
