# Deklarace konzumenta je nezávislá na Pythonu; změny zachytí společná fixture.
PARETO_COLUMNS <- c(
  row_id = "VARCHAR", macro_f1 = "DOUBLE",
  evaluation_manifest_sha256 = "VARCHAR", metrics_sha256 = "VARCHAR",
  dataset_sha256 = "VARCHAR", split_sha256 = "VARCHAR",
  inference_latency_p50_seconds = "DOUBLE", inference_latency_p95_seconds = "DOUBLE",
  inference_notes_per_second = "DOUBLE", inference_joules_per_note = "DOUBLE",
  inference_max_rss_mb = "DOUBLE", inference_gpu_memory_added_bytes = "DOUBLE",
  inference_machines = "VARCHAR", inference_reference_machine = "BOOLEAN",
  training_seconds = "DOUBLE", training_max_rss_mb = "DOUBLE",
  training_gpu_hours = "DOUBLE", training_gpu_energy_kwh = "DOUBLE",
  training_gpu_memory_added_bytes = "DOUBLE", training_machines = "VARCHAR",
  tuning_trials = "BIGINT", tuning_seconds = "DOUBLE", tuning_machines = "VARCHAR"
)

PARETO_NULLABLE <- c(
  "inference_notes_per_second", "inference_joules_per_note", "inference_max_rss_mb",
  "inference_gpu_memory_added_bytes", "training_max_rss_mb", "training_gpu_energy_kwh",
  "training_gpu_memory_added_bytes"
)

read_pareto <- function(path) read_contract_table(path, PARETO_COLUMNS, PARETO_NULLABLE)

pareto_table <- function(pareto) {
  data.frame(
    Řádek = pareto$row_id,
    `Macro-F1` = metric_text(pareto$macro_f1),
    `p50 (ms)` = significant_text(pareto$inference_latency_p50_seconds * 1000),
    `p95 (ms)` = significant_text(pareto$inference_latency_p95_seconds * 1000),
    `Zpráv/s` = significant_text(pareto$inference_notes_per_second),
    `J/zprávu` = significant_text(pareto$inference_joules_per_note),
    `RAM inference (GiB)` = significant_text(pareto$inference_max_rss_mb / 1024),
    `VRAM inference (GiB, přidaná)` = significant_text(pareto$inference_gpu_memory_added_bytes / 1024^3),
    `Trénink (h, medián na fold, celý krok)` = significant_text(pareto$training_seconds / 3600),
    `GPU-h` = significant_text(pareto$training_gpu_hours),
    `kWh GPU` = significant_text(pareto$training_gpu_energy_kwh),
    `RAM tréninku (GiB)` = significant_text(pareto$training_max_rss_mb / 1024),
    `VRAM tréninku (GiB, přidaná)` = significant_text(pareto$training_gpu_memory_added_bytes / 1024^3),
    `Ladění (h)` = significant_text(pareto$tuning_seconds / 3600),
    Pokusy = number_text(pareto$tuning_trials),
    check.names = FALSE
  )
}

pareto_hardware_table <- function(pareto) {
  data.frame(
    Řádek = pareto$row_id,
    Ladění = pareto$tuning_machines,
    Trénink = pareto$training_machines,
    Inference = pareto$inference_machines,
    `Referenční stroj` = ifelse(pareto$inference_reference_machine, "ano", "ne"),
    check.names = FALSE
  )
}

pareto_figure <- function(pareto) {
  ggplot2::ggplot(pareto, ggplot2::aes(
    x = inference_latency_p95_seconds * 1000, y = macro_f1, shape = row_id
  )) +
    ggplot2::geom_point(size = 3) +
    ggplot2::scale_x_log10(labels = significant_text) +
    ggplot2::scale_y_continuous(labels = metric_text) +
    ggplot2::labs(x = "Latence p95 (ms)", y = "Macro-F1", shape = "Řádek") +
    theme_thesis()
}

write_pareto_report <- function(experiment_dir, out_dir) {
  pareto_path <- file.path(experiment_dir, "pareto.parquet")
  pareto <- read_pareto(pareto_path)
  evaluations <- ensure_runs_lineage(pareto, experiment_dir)
  outputs <- file.path(out_dir, c("pareto.tex", "pareto-hardware.tex", "pareto.pdf"))
  sidecars <- paste0(outputs, ".meta.json")
  # Starý sidecar by při selhání exportu nepravdivě popisoval nový soubor.
  unlink(c(outputs, sidecars))
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  tables <- list(pareto = pareto_table(pareto), `pareto-hardware` = pareto_hardware_table(pareto))
  for (label in names(tables)) {
    table <- tables[[label]]
    export_table(table, col.names = names(table),
                 align = if (label == "pareto") paste0("l", strrep("r", ncol(table) - 1)) else "lllll",
                 label = label, widths = NULL, dir = out_dir)
  }
  export_figure(pareto_figure(pareto), height_cm = 10, label = "pareto", dir = out_dir)
  for (output in outputs) write_sidecar(output, pareto_path, evaluations)
  # Neotevíráme výchozí pdf() automatickým vypsáním ggplotu z Rscriptu.
  invisible(c(outputs, sidecars))
}
