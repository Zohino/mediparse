# Deklarace konzumenta je nezávislá na Pythonu; změny zachytí společná fixture.
PARETO_COLUMNS <- c(
  row_id = "VARCHAR", ablation = "VARCHAR", macro_f1 = "DOUBLE",
  evaluation_manifest_sha256 = "VARCHAR", metrics_sha256 = "VARCHAR",
  dataset_sha256 = "VARCHAR", split_sha256 = "VARCHAR",
  inference_latency_p50_seconds = "DOUBLE", inference_latency_p95_seconds = "DOUBLE",
  inference_notes_per_second = "DOUBLE", inference_joules_per_note = "DOUBLE",
  inference_max_rss_mb = "DOUBLE", inference_gpu_memory_with_model_bytes = "DOUBLE",
  inference_model_bytes = "DOUBLE", inference_parameters = "DOUBLE",
  inference_cold_start_seconds = "DOUBLE",
  inference_machines = "VARCHAR", inference_reference_machine = "BOOLEAN",
  training_seconds = "DOUBLE", training_max_rss_mb = "DOUBLE",
  training_gpu_hours = "DOUBLE", training_gpu_energy_kwh = "DOUBLE",
  training_gpu_memory_added_bytes = "DOUBLE", training_machines = "VARCHAR",
  training_energy_kwh = "DOUBLE", training_cost_czk = "DOUBLE",
  inference_cost_czk_per_note = "DOUBLE", operation_matches_training_notes = "DOUBLE",
  break_even = "VARCHAR", break_even_notes = "DOUBLE",
  false_negatives_per_note = "DOUBLE", false_positives_per_note = "DOUBLE",
  czk_per_avoided_mismatch = "DOUBLE", czk_per_avoided_false_negative = "DOUBLE",
  czk_per_avoided_false_positive = "DOUBLE",
  tuning_trials = "BIGINT", tuning_seconds = "DOUBLE", tuning_machines = "VARCHAR"
)

PARETO_NULLABLE <- c(
  "ablation", "czk_per_avoided_mismatch", "czk_per_avoided_false_negative", "czk_per_avoided_false_positive",
  "inference_notes_per_second", "inference_joules_per_note", "inference_max_rss_mb",
  "inference_gpu_memory_with_model_bytes", "training_max_rss_mb", "training_gpu_energy_kwh",
  "training_gpu_memory_added_bytes", "training_energy_kwh", "training_cost_czk",
  "inference_cost_czk_per_note", "operation_matches_training_notes", "break_even", "break_even_notes"
)

read_pareto <- function(path) read_contract_table(path, PARETO_COLUMNS, PARETO_NULLABLE)

# Podrobnosti provozních měření patří do \caption práce, aby hlavičky zůstaly krátké.
pareto_table <- function(pareto) {
  data.frame(
    Řádek = pareto$row_id,
    `Macro-F1` = metric_text(pareto$macro_f1),
    `p50 (ms)` = significant_text(pareto$inference_latency_p50_seconds * 1000),
    `p95 (ms)` = significant_text(pareto$inference_latency_p95_seconds * 1000),
    `Zpráv/s` = significant_text(pareto$inference_notes_per_second),
    `J/zprávu` = significant_text(pareto$inference_joules_per_note),
    `RAM (GiB)` = significant_text(pareto$inference_max_rss_mb / 1024),
    `VRAM (GiB)` = significant_text(pareto$inference_gpu_memory_with_model_bytes / 1024^3),
    check.names = FALSE
  )
}

pareto_model_table <- function(pareto) {
  data.frame(
    Řádek = pareto$row_id,
    `Parametry (mil.)` = significant_text(pareto$inference_parameters / 1e6),
    `Model (MiB)` = significant_text(pareto$inference_model_bytes / 1024^2),
    `Studený start (s)` = significant_text(pareto$inference_cold_start_seconds),
    check.names = FALSE
  )
}

# Medián na fold, celý krok a přidanou VRAM vysvětlí \caption práce místo hlaviček.
pareto_training_table <- function(pareto) {
  data.frame(
    Řádek = pareto$row_id,
    `Trénink (h)` = significant_text(pareto$training_seconds / 3600),
    `GPU-h` = significant_text(pareto$training_gpu_hours),
    `kWh GPU` = significant_text(pareto$training_gpu_energy_kwh),
    `RAM (GiB)` = significant_text(pareto$training_max_rss_mb / 1024),
    `VRAM (GiB)` = significant_text(pareto$training_gpu_memory_added_bytes / 1024^3),
    `Ladění (h)` = significant_text(pareto$tuning_seconds / 3600),
    Pokusy = number_text(pareto$tuning_trials),
    check.names = FALSE
  )
}

machine_label <- function(x) {
  simplified <- gsub("\\(R\\)|\\(TM\\)|[[:space:]]*[[:digit:]]+-Core Processor|NVIDIA |GeForce | Laptop GPU", "", x)
  trimws(gsub("[[:space:]]+", " ", simplified))
}

pareto_hardware_table <- function(pareto) {
  data.frame(
    Řádek = pareto$row_id,
    Ladění = machine_label(pareto$tuning_machines),
    Trénink = machine_label(pareto$training_machines),
    Inference = machine_label(pareto$inference_machines),
    `Referenční stroj` = ifelse(pareto$inference_reference_machine, "ano", "ne"),
    check.names = FALSE
  )
}

ROW_SHAPES <- c(1, 2, 0, 3, 4, 5, 6)

row_shapes <- function(row_ids) {
  rows <- unique(row_ids)
  rows <- rows[order(endsWith(rows, " (CPU)"), rows)]
  if (length(rows) > length(ROW_SHAPES)) {
    stop(sprintf("Graf má %d tvarů, řádků je %d.", length(ROW_SHAPES), length(rows)))
  }
  stats::setNames(ROW_SHAPES[seq_along(rows)], rows)
}

axis_number <- function(x) {
  format(x, decimal.mark = ",", big.mark = NBSP,
         scientific = FALSE, trim = TRUE, drop0trailing = TRUE)
}

pareto_figure <- function(pareto) {
  ggplot2::ggplot(pareto, ggplot2::aes(
    x = inference_latency_p95_seconds * 1000, y = macro_f1, shape = row_id
  )) +
    ggplot2::geom_point(size = 3, fill = NA) +
    ggplot2::scale_shape_manual(values = row_shapes(pareto$row_id)) +
    ggplot2::scale_x_log10(labels = axis_number) +
    ggplot2::scale_y_continuous(labels = metric_text) +
    ggplot2::labs(x = "Latence p95 (ms)", y = "Macro-F1", shape = "Řádek") +
    theme_thesis() +
    ggplot2::theme(text = ggplot2::element_text(size = 11))
}

total_cost_table <- function(pareto) {
  comparisons <- vapply(seq_len(nrow(pareto)), function(i) {
    state <- pareto$break_even[i]
    if (is.na(state)) return("–")
    notes <- significant_text(pareto$break_even_notes[i] / 1000)
    switch(state,
      row_cheaper = "vždy levnější",
      reference_cheaper = "vždy dražší",
      row_pays_off = paste("levnější od", notes, "tis. zpráv"),
      reference_pays_off = paste("dražší od", notes, "tis. zpráv"),
      equal = "stejná cena",
      stop(sprintf("Neznámý stav bodu zvratu: %s", state))
    )
  }, character(1))
  data.frame(
    Řádek = pareto$row_id,
    `Provoz (Kč/mil. zpráv)` = significant_text(pareto$inference_cost_czk_per_note * 1e6),
    `Trénink (kWh)` = significant_text(pareto$training_energy_kwh),
    `Trénink (Kč)` = significant_text(pareto$training_cost_czk),
    `Provoz = trénink (tis. zpráv)` = significant_text(pareto$operation_matches_training_notes / 1000),
    `Proti referenci` = comparisons,
    check.names = FALSE
  )
}

incremental_cost_table <- function(pareto) {
  data.frame(
    Řádek = pareto$row_id,
    Neshody = significant_text((pareto$false_negatives_per_note + pareto$false_positives_per_note) * 1000),
    FN = significant_text(pareto$false_negatives_per_note * 1000),
    FP = significant_text(pareto$false_positives_per_note * 1000),
    `Provoz (Kč/mil. zpráv)` = significant_text(pareto$inference_cost_czk_per_note * 1e6),
    `Kč/1 000 odstr. neshod` = significant_text(pareto$czk_per_avoided_mismatch * 1000),
    `Kč/1 000 odstr. FN` = significant_text(pareto$czk_per_avoided_false_negative * 1000),
    `Kč/1 000 odstr. FP` = significant_text(pareto$czk_per_avoided_false_positive * 1000),
    check.names = FALSE
  )
}

total_cost_figure <- function(pareto) {
  measured <- pareto[!is.na(pareto$training_cost_czk) & !is.na(pareto$inference_cost_czk_per_note), ]
  volumes <- 10^(3:8)
  data <- measured[rep(seq_len(nrow(measured)), each = length(volumes)), ]
  data$notes <- rep(volumes, times = nrow(measured))
  data$cost_czk <- data$training_cost_czk + data$notes * data$inference_cost_czk_per_note
  ggplot2::ggplot(data, ggplot2::aes(x = notes, y = cost_czk, shape = row_id, group = row_id)) +
    ggplot2::geom_line(linewidth = 0.3) +
    ggplot2::geom_point(size = 3, fill = NA) +
    ggplot2::scale_shape_manual(values = row_shapes(pareto$row_id)) +
    ggplot2::scale_x_log10(labels = axis_number) +
    ggplot2::scale_y_log10(labels = axis_number) +
    ggplot2::labs(x = "Zpráv za rok", y = "Elektřina za první rok (Kč)", shape = "Řádek") +
    theme_thesis() +
    ggplot2::theme(text = ggplot2::element_text(size = 11))
}

write_pareto_report <- function(experiment_dir, out_dir) {
  pareto_path <- file.path(experiment_dir, "pareto.parquet")
  pareto <- read_pareto(pareto_path)
  evaluations <- ensure_runs_lineage(pareto, experiment_dir)
  pareto <- pareto[is.na(pareto$ablation), ]
  outputs <- file.path(out_dir, c("pareto.tex", "pareto-model.tex", "pareto-training.tex", "pareto-hardware.tex", "pareto.pdf", "total-cost.tex", "total-cost.pdf", "incremental-cost.tex"))
  table <- pareto_table(pareto)
  model <- pareto_model_table(pareto)
  training <- pareto_training_table(pareto)
  hardware <- pareto_hardware_table(pareto)
  cost <- total_cost_table(pareto)
  incremental <- incremental_cost_table(pareto)
  export_with_sidecars(outputs, pareto_path, evaluations, function() {
    export_table(table, col.names = names(table), align = paste0("l", strrep("r", ncol(table) - 1)),
                 label = "pareto", widths = c(20, 11, 10, 10, 11, 11, 11, 16), dir = out_dir, indent = FALSE)
    export_table(model, col.names = names(model), align = "lrrr",
                 label = "pareto-model", widths = c(28, 24, 24, 24), dir = out_dir, indent = FALSE)
    export_table(training, col.names = names(training), align = paste0("l", strrep("r", ncol(training) - 1)),
                 label = "pareto-training", widths = c(20, 11, 10, 9, 11, 16, 12, 11), dir = out_dir, indent = FALSE)
    export_table(hardware, col.names = names(hardware), align = strrep("l", ncol(hardware)),
                 label = "pareto-hardware", widths = c(22, 24, 18, 22, 14), dir = out_dir, indent = FALSE)
    export_table(cost, col.names = names(cost), align = "lrrrrl",
                 label = "total-cost", widths = c(21, 15, 12, 12, 17, 23), dir = out_dir, indent = FALSE)
    export_table(incremental, col.names = names(incremental), align = "lrrrrrrr",
                 label = "incremental-cost", widths = c(19, 11, 9, 9, 14, 14, 12, 12), dir = out_dir, indent = FALSE)
    export_figure(total_cost_figure(pareto), height_cm = 9, label = "total-cost", dir = out_dir)
    export_figure(pareto_figure(pareto), height_cm = 10, label = "pareto", dir = out_dir)
  })
}
