# Konzument drží vlastní deklaraci; sdílená fixture zachytí změnu producenta.
RUNS_COLUMNS <- c(
  row_id = "VARCHAR", diagnosis = "VARCHAR", test_notes = "BIGINT",
  test_positives = "BIGINT", precision = "DOUBLE", recall = "DOUBLE",
  f1 = "DOUBLE", accuracy = "DOUBLE", roc_auc_mean = "DOUBLE", roc_auc_sd = "DOUBLE",
  pr_auc_mean = "DOUBLE", pr_auc_sd = "DOUBLE", evaluation_manifest_sha256 = "VARCHAR",
  metrics_sha256 = "VARCHAR", dataset_sha256 = "VARCHAR", split_sha256 = "VARCHAR",
  evaluation_commit = "VARCHAR", evaluation_dirty = "BOOLEAN"
)

read_runs <- function(path) read_contract_table(path, RUNS_COLUMNS)

DECISION_LABELS <- c(precision = "Přesnost", recall = "Úplnost", f1 = "F1", accuracy = "Správnost")

diagnosis_labels <- function(keys, candidates_path) {
  candidates <- jsonlite::fromJSON(candidates_path, simplifyVector = FALSE)$candidates
  vapply(keys, function(key) {
    label <- candidates[[key]]$label_cs
    if (!is_single_string(label)) {
      stop(sprintf("Soubor %s: diagnóza %s nemá label_cs.", candidates_path, key))
    }
    label
  }, character(1), USE.NAMES = FALSE)
}


runs_table <- function(runs, labels) {
  out <- data.frame(
    Řádek = runs$row_id,
    Diagnóza = labels,
    Zprávy = format_number(runs$test_notes),
    Pozitivní = number_text(runs$test_positives),
    check.names = FALSE
  )
  for (name in names(DECISION_LABELS)) {
    out[[DECISION_LABELS[[name]]]] <- metric_text(runs[[name]])
  }
  out[["ROC AUC"]] <- paste(metric_text(runs$roc_auc_mean), "±", metric_text(runs$roc_auc_sd))
  out[["PR AUC"]] <- paste(metric_text(runs$pr_auc_mean), "±", metric_text(runs$pr_auc_sd))
  out
}

runs_figure <- function(runs, labels) {
  plotted <- c("f1", "roc_auc_mean", "pr_auc_mean")
  metric_labels <- c("F1", "ROC AUC", "PR AUC")
  data <- data.frame(
    radek = factor(rep(runs$row_id, each = 3), levels = unique(runs$row_id)),
    diagnoza = factor(rep(labels, each = 3), levels = rev(unique(labels))),
    metrika = factor(rep(metric_labels, nrow(runs)), levels = metric_labels),
    hodnota = as.vector(t(as.matrix(runs[plotted])))
  )
  ggplot2::ggplot(data, ggplot2::aes(x = hodnota, y = diagnoza, fill = metrika)) +
    ggplot2::geom_col(position = "dodge") +
    ggplot2::facet_wrap(~radek, ncol = 2) +
    ggplot2::scale_x_continuous(
      limits = c(0, 1), labels = function(x) format(x, decimal.mark = ",", trim = TRUE)
    ) +
    ggplot2::labs(x = "Hodnota", y = NULL, fill = NULL) +
    theme_thesis()
}

write_runs_report <- function(experiment_dir, out_dir, candidates_path) {
  # Konvence pravidla run_table v workflow/rules/experiment.smk váže tabulku k experimentu.
  runs_path <- file.path(experiment_dir, "runs.parquet")
  runs <- read_runs(runs_path)
  evaluations <- ensure_runs_lineage(runs, experiment_dir)
  if (anyDuplicated(runs[c("row_id", "diagnosis")])) {
    stop(sprintf("Soubor %s: opakovaný řádek a diagnóza.", runs_path))
  }
  labels <- diagnosis_labels(runs$diagnosis, candidates_path)
  table <- runs_table(runs, labels)
  plot <- runs_figure(runs, labels)
  outputs <- file.path(out_dir, c("runs.tex", "runs.pdf"))
  sidecars <- paste0(outputs, ".meta.json")
  # Starý sidecar by při selhání exportu nepravdivě popisoval nový soubor.
  unlink(c(outputs, sidecars))
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  # Návratový markdown patří Quarto; report potřebuje jen zapsaný fragment LaTeXu.
  export_table(table, col.names = names(table), align = "llrrrrrrrr",
               label = "runs", widths = NULL, dir = out_dir)
  export_figure(plot, height_cm = 2 + 4 * ceiling(length(unique(runs$row_id)) / 2),
                label = "runs", dir = out_dir)
  for (output in outputs) write_sidecar(output, runs_path, evaluations)
  # Vypsání ggplotu v Rscriptu by otevřelo výchozí pdf() bez písma práce.
  invisible(c(outputs, sidecars))
}
