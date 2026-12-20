COST_FOLDS_COLUMNS <- c(
  row_id = "VARCHAR", ablation = "VARCHAR", fold = "BIGINT", device = "VARCHAR",
  evaluation_manifest_sha256 = "VARCHAR", metrics_sha256 = "VARCHAR",
  dataset_sha256 = "VARCHAR", split_sha256 = "VARCHAR",
  inference_latency_p50_seconds = "DOUBLE", inference_latency_p95_seconds = "DOUBLE",
  inference_notes_per_second = "DOUBLE", inference_joules_per_note = "DOUBLE",
  inference_cost_czk_per_note = "DOUBLE", inference_cost_czk_per_note_max_cpu_power = "DOUBLE",
  inference_cost_czk_per_note_min_price = "DOUBLE", inference_cost_czk_per_note_max_price = "DOUBLE",
  cost_model_sha256 = "VARCHAR"
)

COST_FOLDS_NULLABLE <- c(
  "ablation", "inference_notes_per_second", "inference_joules_per_note",
  "inference_cost_czk_per_note", "inference_cost_czk_per_note_max_cpu_power",
  "inference_cost_czk_per_note_min_price", "inference_cost_czk_per_note_max_price"
)

read_cost_folds <- function(path) read_contract_table(path, COST_FOLDS_COLUMNS, COST_FOLDS_NULLABLE)

measured_row <- function(row_id, device) {
  ifelse(device == "cpu" & row_id %in% row_id[device == "cuda"],
         paste0(row_id, " (CPU)"), row_id)
}

fold_range <- function(x) {
  if (anyNA(x)) return(rep(NA_real_, 3))
  c(stats::median(x), min(x), max(x))
}

cost_folds_table <- function(folds) {
  quantities <- c("Latence p50 (ms)", "Latence p95 (ms)", "Energie (J/zprávu)",
                  "Cena (Kč/mil. zpráv)", "Kapacita (mil. zpráv/den)")
  rows <- lapply(unique(folds$row_id), function(row_id) {
    data <- folds[folds$row_id == row_id, ]
    values <- list(data$inference_latency_p50_seconds * 1000,
                   data$inference_latency_p95_seconds * 1000,
                   data$inference_joules_per_note,
                   data$inference_cost_czk_per_note * 1e6,
                   data$inference_notes_per_second * 86400 / 1e6)
    ranges <- vapply(values, fold_range, numeric(3))
    data.frame(Řádek = row_id, Veličina = quantities,
               Medián = significant_text(ranges[1, ]),
               Nejnižší = significant_text(ranges[2, ]),
               Nejvyšší = significant_text(ranges[3, ]), check.names = FALSE)
  })
  do.call(rbind, rows)
}

COST_SCENARIOS <- c(
  Základ = "inference_cost_czk_per_note",
  `CPU nejvýše` = "inference_cost_czk_per_note_max_cpu_power",
  `Nejnižší cena` = "inference_cost_czk_per_note_min_price",
  `Nejvyšší cena` = "inference_cost_czk_per_note_max_price"
)

cost_sensitivity_table <- function(folds) {
  rows <- unique(folds$row_id)
  scenarios <- lapply(COST_SCENARIOS, function(column) {
    vapply(rows, function(row_id) {
      significant_text(fold_range(folds[folds$row_id == row_id, column] * 1e6)[1])
    }, character(1))
  })
  data.frame(Řádek = rows, scenarios, check.names = FALSE)
}

cost_sensitivity_figure <- function(folds) {
  shapes <- row_shapes(folds$row_id)
  data <- do.call(rbind, lapply(names(COST_SCENARIOS), function(scenario) {
    data.frame(row_id = folds$row_id, scenario = scenario,
               cost = folds[[COST_SCENARIOS[[scenario]]]] * 1e6)
  }))
  data <- data[!is.na(data$cost), ]
  data$scenario <- factor(data$scenario, levels = rev(names(COST_SCENARIOS)))
  ggplot2::ggplot(data, ggplot2::aes(x = cost, y = scenario, shape = row_id)) +
    ggplot2::geom_point(size = 3, fill = NA) +
    ggplot2::scale_shape_manual(values = shapes) +
    ggplot2::scale_x_log10(labels = axis_number) +
    ggplot2::labs(x = "Elektřina na milion zpráv (Kč)", y = NULL, shape = "Řádek") +
    theme_thesis() +
    ggplot2::theme(text = ggplot2::element_text(size = 11))
}

write_cost_folds_report <- function(experiment_dir, out_dir) {
  path <- file.path(experiment_dir, "cost_folds.parquet")
  folds <- read_cost_folds(path)
  evaluations <- ensure_runs_lineage(folds, experiment_dir)
  folds <- folds[is.na(folds$ablation), ]
  folds$row_id <- measured_row(folds$row_id, folds$device)
  outputs <- file.path(out_dir, c("cost-folds.tex", "cost-sensitivity.tex", "cost-sensitivity.pdf"))
  ranges <- cost_folds_table(folds)
  sensitivity <- cost_sensitivity_table(folds)
  export_with_sidecars(outputs, path, evaluations, function() {
    export_table(ranges, col.names = names(ranges), align = "llrrr",
                 label = "cost-folds", widths = c(22, 33, 15, 15, 15), dir = out_dir, indent = FALSE)
    export_table(sensitivity, col.names = names(sensitivity), align = "lrrrr",
                 label = "cost-sensitivity", widths = c(24, 19, 19, 19, 19), dir = out_dir, indent = FALSE)
    export_figure(cost_sensitivity_figure(folds), height_cm = 8, label = "cost-sensitivity", dir = out_dir)
  })
}
