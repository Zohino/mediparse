CALIBRATION_COLUMNS <- c(
  row_id = "VARCHAR", diagnosis = "VARCHAR", method = "VARCHAR",
  brier_mean = "DOUBLE", brier_sd = "DOUBLE", ece_mean = "DOUBLE", ece_sd = "DOUBLE",
  validation_brier_mean = "DOUBLE",
  evaluation_manifest_sha256 = "VARCHAR", metrics_sha256 = "VARCHAR",
  dataset_sha256 = "VARCHAR", split_sha256 = "VARCHAR"
)
CALIBRATION_BINS_COLUMNS <- c(
  row_id = "VARCHAR", diagnosis = "VARCHAR", method = "VARCHAR", bin = "BIGINT", notes = "BIGINT", positives = "BIGINT",
  mean_probability = "DOUBLE", observed_share = "DOUBLE",
  evaluation_manifest_sha256 = "VARCHAR", metrics_sha256 = "VARCHAR",
  dataset_sha256 = "VARCHAR", split_sha256 = "VARCHAR"
)

read_calibration <- function(path) read_contract_table(path, CALIBRATION_COLUMNS)
read_calibration_bins <- function(path) read_contract_table(path, CALIBRATION_BINS_COLUMNS)

CALIBRATION_METHOD_LABELS <- c(platt = "Platt", isotonic = "izotonická")

calibration_method_labels <- function(method) {
  if (any(!method %in% names(CALIBRATION_METHOD_LABELS))) stop("Neznámý převod kalibrace.")
  unname(CALIBRATION_METHOD_LABELS[method])
}

calibration_table <- function(data, labels) {
  data <- data[order(match(data$diagnosis, names(labels))), ]
  data.frame(
    Diagnóza = ifelse(duplicated(data$diagnosis), "", labels[data$diagnosis]),
    Model = ifelse(duplicated(data[c("diagnosis", "row_id")]), "", data$row_id),
    Převod = calibration_method_labels(data$method),
    `Brier (průměr ± SD)` = paste(significant_text(data$brier_mean), "±", significant_text(data$brier_sd)),
    `ECE (průměr ± SD)` = paste(significant_text(data$ece_mean), "±", significant_text(data$ece_sd)),
    check.names = FALSE
  )
}

calibration_figure <- function(data, labels) {
  data$diagnóza <- factor(labels[data$diagnosis], levels = unname(labels))
  data$převod <- factor(calibration_method_labels(data$method), levels = unname(CALIBRATION_METHOD_LABELS))
  ggplot2::ggplot(data, ggplot2::aes(x = mean_probability, y = observed_share,
                                   colour = row_id, shape = row_id, group = row_id)) +
    ggplot2::geom_abline(slope = 1, intercept = 0, linewidth = 0.3, colour = "grey50") +
    ggplot2::geom_line(linewidth = 0.4) +
    ggplot2::geom_point(ggplot2::aes(size = notes)) +
    ggplot2::facet_grid(diagnóza ~ převod,
                        labeller = ggplot2::labeller(diagnóza = ggplot2::label_wrap_gen(15))) +
    ggplot2::scale_x_continuous(limits = c(0, 1), labels = axis_number) +
    ggplot2::scale_y_continuous(limits = c(0, 1), labels = axis_number) +
    ggplot2::scale_size_continuous(transform = "log10", range = c(1, 4), labels = axis_number) +
    ggplot2::scale_shape_manual(values = row_shapes(data$row_id)) +
    ggplot2::labs(x = "Průměrná předpovězená pravděpodobnost", y = "Skutečný podíl pozitivních",
                  colour = "Model", shape = "Model", size = "Počet zpráv") +
    theme_thesis() + ggplot2::theme(legend.position = "bottom", legend.box = "vertical")
}

write_calibration_report <- function(experiment_dir, out_dir, candidates_path) {
  paths <- file.path(experiment_dir, c("calibration.parquet", "calibration_bins.parquet"))
  data <- read_calibration(paths[1])
  bins <- read_calibration_bins(paths[2])
  manifest_path <- file.path(experiment_dir, "calibration_manifest.json")
  ensure_manifest_digest(manifest_path, "calibration_sha256", paths[1])
  ensure_manifest_digest(manifest_path, "bins_sha256", paths[2])
  evaluations <- unique(c(ensure_runs_lineage(data, experiment_dir), ensure_runs_lineage(bins, experiment_dir)))
  diagnoses <- unique(data$diagnosis)
  labels <- stats::setNames(diagnosis_labels(diagnoses, candidates_path), diagnoses)
  table <- calibration_table(data, labels)
  outputs <- file.path(out_dir, c("calibration.tex", "calibration.pdf"))
  export_with_sidecars(outputs, c(paths, manifest_path), evaluations, function() {
    export_table(table, col.names = names(table), align = "lllrr", label = "calibration",
                 widths = c(20, 17, 15, 24, 24), dir = out_dir, indent = FALSE)
    export_figure(calibration_figure(bins, labels), height_cm = 20, label = "calibration", dir = out_dir)
  })
}
