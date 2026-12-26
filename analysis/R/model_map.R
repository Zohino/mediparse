QUALITY_COLUMNS <- c(
  row_id = "VARCHAR", baseline_row_id = "VARCHAR", metric = "VARCHAR", diagnosis = "VARCHAR",
  estimate = "DOUBLE", low = "DOUBLE", high = "DOUBLE", fold_min = "DOUBLE", fold_max = "DOUBLE",
  evaluation_manifest_sha256 = "VARCHAR", metrics_sha256 = "VARCHAR",
  dataset_sha256 = "VARCHAR", split_sha256 = "VARCHAR"
)
QUALITY_NULLABLE <- c("baseline_row_id", "diagnosis")

COST_COMPARISONS_COLUMNS <- c(
  row_id = "VARCHAR", baseline_row_id = "VARCHAR",
  inference_cost_czk_per_note_difference = "DOUBLE",
  czk_per_avoided_mismatch = "DOUBLE", czk_per_avoided_false_negative = "DOUBLE",
  czk_per_avoided_false_positive = "DOUBLE",
  evaluation_manifest_sha256 = "VARCHAR", metrics_sha256 = "VARCHAR",
  baseline_evaluation_manifest_sha256 = "VARCHAR", baseline_metrics_sha256 = "VARCHAR",
  dataset_sha256 = "VARCHAR", split_sha256 = "VARCHAR", cost_model_sha256 = "VARCHAR"
)
COST_COMPARISONS_NULLABLE <- c(
  "inference_cost_czk_per_note_difference", "czk_per_avoided_mismatch",
  "czk_per_avoided_false_negative", "czk_per_avoided_false_positive"
)

read_quality <- function(path) read_contract_table(path, QUALITY_COLUMNS, QUALITY_NULLABLE)
read_cost_comparisons <- function(path) read_contract_table(path, COST_COMPARISONS_COLUMNS, COST_COMPARISONS_NULLABLE)

signed_text <- function(x, format = metric_text) {
  ifelse(is.na(x), "–", paste0(ifelse(x < 0, "−", "+"), format(abs(x))))
}

per_thousand_text <- function(x) {
  ifelse(is.na(x), "–", formatC(x, format = "f", digits = 1, decimal.mark = ","))
}

quality_interval_text <- function(data, scale = 1, signed = FALSE) {
  formatter <- if (scale == 1000) per_thousand_text else metric_text
  render <- if (signed) function(x) signed_text(x, formatter) else formatter
  paste0(render(data$estimate * scale), " [", render(data$low * scale), ";", NBSP, render(data$high * scale), "]")
}

quality_fold_text <- function(data, signed = FALSE) {
  render <- if (signed) signed_text else metric_text
  paste0(render(data$fold_min), "; ", render(data$fold_max))
}

pair_label <- function(data) paste(data$row_id, "−", data$baseline_row_id)
pair_keys <- function(data) paste(data$baseline_row_id, data$row_id, sep = "/")

model_map_table <- function(quality, pareto, folds) {
  main <- quality[is.na(quality$baseline_row_id), ]
  properties <- c(
    "Macro-F1 [95% interval]", "Macro-F1, rozsah foldů", "FN na 1 000 zpráv [interval]",
    "FP na 1 000 zpráv [interval]", "Zařízení inference", "Latence p95 (ms)",
    "Latence p95 na CPU (ms)", "Energie (J/zprávu)", "Elektřina (Kč/mil. zpráv)",
    "CO₂ (g/mil. zpráv)", "RAM (GiB)", "VRAM (GiB)", "Trénink (h)",
    "Trénink (GPU-h)", "Trénink (kWh)", "Trénink (Kč)", "CO₂ tréninku (kg)"
  )
  columns <- lapply(pareto$row_id, function(row_id) {
    values <- main[main$row_id == row_id, ]
    p <- pareto[pareto$row_id == row_id, ]
    measured <- folds[folds$row_id == row_id, ]
    device <- if ("cuda" %in% measured$device) "GPU" else "CPU"
    cpu <- measured[measured$device == "cpu", "inference_latency_p95_seconds"]
    cpu_latency <- if (device == "CPU") p$inference_latency_p95_seconds else if (length(cpu)) fold_range(cpu)[1] else NA_real_
    macro <- values[values$metric == "macro_f1", ]
    c(
      quality_interval_text(macro), quality_fold_text(macro),
      quality_interval_text(values[values$metric == "false_negatives_per_note", ], 1000),
      quality_interval_text(values[values$metric == "false_positives_per_note", ], 1000),
      device, significant_text(p$inference_latency_p95_seconds * 1000),
      significant_text(cpu_latency * 1000), significant_text(p$inference_joules_per_note),
      significant_text(p$inference_cost_czk_per_note * 1e6),
      significant_text(p$inference_kg_co2_per_note * 1e9),
      significant_text(p$inference_max_rss_mb / 1024),
      significant_text(p$inference_gpu_memory_with_model_bytes / 1024^3),
      significant_text(p$training_seconds / 3600), significant_text(p$training_gpu_hours),
      significant_text(p$training_energy_kwh), significant_text(p$training_cost_czk),
      significant_text(p$training_kg_co2)
    )
  })
  names(columns) <- pareto$row_id
  data.frame(Vlastnost = properties, columns, check.names = FALSE)
}

quality_diagnoses_table <- function(quality, row_ids, labels) {
  columns <- lapply(row_ids, function(row_id) {
    data <- quality[quality$row_id == row_id & is.na(quality$baseline_row_id), ]
    keys <- ifelse(is.na(data$diagnosis), data$metric, data$diagnosis)
    quality_interval_text(data[match(c(names(labels), "macro_f1"), keys), ])
  })
  names(columns) <- row_ids
  data.frame(Diagnóza = c(unname(labels), "Macro-F1"), columns, check.names = FALSE)
}

model_differences_table <- function(quality) {
  macro <- quality[!is.na(quality$baseline_row_id) & quality$metric == "macro_f1", ]
  selected <- function(metric) {
    data <- quality[!is.na(quality$baseline_row_id) & quality$metric == metric, ]
    data[match(pair_keys(macro), pair_keys(data)), ]
  }
  data.frame(
    Dvojice = pair_label(macro),
    `Δ macro-F1 [95% interval]` = quality_interval_text(macro, signed = TRUE),
    `Rozsah foldů` = quality_fold_text(macro, signed = TRUE),
    `Δ FN na 1 000 zpráv [interval]` = quality_interval_text(selected("false_negatives_per_note"), 1000, TRUE),
    `Δ FP na 1 000 zpráv [interval]` = quality_interval_text(selected("false_positives_per_note"), 1000, TRUE),
    check.names = FALSE
  )
}

pair_cost_table <- function(quality, comparisons) {
  mismatches <- quality[!is.na(quality$baseline_row_id) & quality$metric == "mismatches_per_note", ]
  mismatches <- mismatches[match(pair_keys(comparisons), pair_keys(mismatches)), ]
  data.frame(
    Dvojice = pair_label(comparisons),
    `Δ neshody na 1 000 zpráv [interval]` = quality_interval_text(mismatches, 1000, TRUE),
    `Δ provoz (Kč/mil. zpráv)` = signed_text(comparisons$inference_cost_czk_per_note_difference * 1e6),
    `Kč/1 000 odstr. neshod` = significant_text(comparisons$czk_per_avoided_mismatch * 1000),
    `Kč/1 000 odstr. FN` = significant_text(comparisons$czk_per_avoided_false_negative * 1000),
    `Kč/1 000 odstr. FP` = significant_text(comparisons$czk_per_avoided_false_positive * 1000),
    check.names = FALSE
  )
}

model_differences_figure <- function(quality, labels) {
  data <- quality[!is.na(quality$baseline_row_id) & quality$metric %in% c("f1", "macro_f1"), ]
  data$pair <- factor(pair_label(data), levels = unique(pair_label(data)))
  data$diagnosis <- factor(ifelse(is.na(data$diagnosis), "Macro-F1", labels[data$diagnosis]),
                           levels = rev(c(unname(labels), "Macro-F1")))
  # Na společné ose by úzké intervaly byly užší než bod.
  ggplot2::ggplot(data, ggplot2::aes(x = estimate, y = diagnosis)) +
    ggplot2::geom_vline(xintercept = 0, linewidth = 0.3) +
    ggplot2::geom_segment(ggplot2::aes(x = low, xend = high, yend = diagnosis),
                          linewidth = 0.8, colour = "grey40") +
    ggplot2::geom_point(size = 0.7, stroke = 0) +
    ggplot2::facet_wrap(~pair, ncol = 2, scales = "free_x") +
    ggplot2::scale_x_continuous(
      n.breaks = 3, labels = function(x) ifelse(x == 0, "0", signed_text(x))
    ) +
    ggplot2::labs(x = "Δ F1 [95% interval]", y = NULL) + theme_thesis()
}

export_model_differences <- function(quality, labels, label, out_dir) {
  table <- model_differences_table(quality)
  export_table(table, col.names = names(table), align = "lrrrr", label = label,
               widths = c(30, 20, 10, 20, 20), dir = out_dir, indent = FALSE)
  export_figure(model_differences_figure(quality, labels),
                height_cm = 2 + 6 * ceiling(length(unique(pair_keys(quality[!is.na(quality$baseline_row_id), ]))) / 2),
                label = label, dir = out_dir)
}

ensure_model_map_lineage <- function(quality, pareto, folds, comparisons, experiment_dir) {
  tables <- list(quality, pareto, folds, comparisons)
  evaluations <- unlist(lapply(tables, ensure_runs_lineage, experiment_dir = experiment_dir), use.names = FALSE)
  baseline <- comparisons
  baseline$row_id <- baseline$baseline_row_id
  baseline$evaluation_manifest_sha256 <- baseline$baseline_evaluation_manifest_sha256
  baseline$metrics_sha256 <- baseline$baseline_metrics_sha256
  evaluations <- unique(c(evaluations, ensure_runs_lineage(baseline, experiment_dir)))
  populations <- lapply(tables, function(data) unique(data$row_id))
  # První řádek matice vystupuje v cenách dvojic pouze jako základna.
  populations[[4]] <- unique(c(comparisons$row_id, comparisons$baseline_row_id))
  if (!all(vapply(populations, setequal, logical(1), populations[[1]]))) {
    stop("Tabulky mapy mají různé množiny row_id.")
  }
  if (!setequal(pair_keys(quality[!is.na(quality$baseline_row_id), ]), pair_keys(comparisons))) {
    stop("Tabulky mapy mají různé množiny dvojic.")
  }
  evaluations
}

write_model_map_report <- function(experiment_dir, out_dir, candidates_path) {
  paths <- file.path(experiment_dir, c("quality.parquet", "pareto.parquet", "cost_folds.parquet", "cost_comparisons.parquet"))
  quality <- read_quality(paths[1])
  pareto <- read_pareto(paths[2])
  folds <- read_cost_folds(paths[3])
  comparisons <- read_cost_comparisons(paths[4])
  pareto <- pareto[is.na(pareto$ablation), ]
  folds <- folds[is.na(folds$ablation), ]
  manifest_path <- file.path(experiment_dir, "quality_manifest.json")
  ensure_manifest_digest(manifest_path, "quality_sha256", paths[1])
  evaluations <- ensure_model_map_lineage(quality, pareto, folds, comparisons, experiment_dir)
  diagnoses <- unique(quality$diagnosis[!is.na(quality$diagnosis)])
  labels <- stats::setNames(diagnosis_labels(diagnoses, candidates_path), diagnoses)
  tables <- list(
    `model-map` = model_map_table(quality, pareto, folds),
    `quality-diagnoses` = quality_diagnoses_table(quality, pareto$row_id, labels),
    `incremental-cost` = pair_cost_table(quality, comparisons)
  )
  model_widths <- c(30, rep(70 / nrow(pareto), nrow(pareto)))
  widths <- list(
    `model-map` = model_widths,
    `quality-diagnoses` = model_widths,
    `incremental-cost` = c(30, 24, 13, 13, 10, 10)
  )
  outputs <- file.path(out_dir, c(paste0(names(tables), ".tex"), "model-differences.tex", "model-differences.pdf"))
  export_with_sidecars(outputs, c(paths, manifest_path), evaluations, function() {
    for (name in names(tables)) {
      table <- tables[[name]]
      export_table(table, col.names = names(table), align = paste0("l", strrep("r", ncol(table) - 1)),
                   label = name, widths = widths[[name]],
                   dir = out_dir, indent = FALSE)
    }
    export_model_differences(quality, labels, "model-differences", out_dir)
  })
}
