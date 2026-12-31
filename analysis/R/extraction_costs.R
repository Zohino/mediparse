EXTRACTION_COSTS_COLUMNS <- c(
  method = "VARCHAR", device = "VARCHAR", latency_p50_seconds = "DOUBLE",
  latency_p95_seconds = "DOUBLE", notes_per_second = "DOUBLE", joules_per_note = "DOUBLE",
  cost_czk_per_note = "DOUBLE", costs_sha256 = "VARCHAR", cost_model_sha256 = "VARCHAR"
)
EXTRACTION_COSTS_NULLABLE <- c("notes_per_second", "joules_per_note", "cost_czk_per_note")

read_extraction_costs <- function(path) {
  read_contract_table(path, EXTRACTION_COSTS_COLUMNS, EXTRACTION_COSTS_NULLABLE)
}

extraction_costs_table <- function(costs) {
  data.frame(
    Cesta = unname(EXTRACTION_METHOD_LABELS[costs$method]),
    Zařízení = ifelse(costs$device == "cuda", "GPU", "CPU"),
    `Latence p50 (ms)` = significant_text(costs$latency_p50_seconds * 1000),
    `Latence p95 (ms)` = significant_text(costs$latency_p95_seconds * 1000),
    `Propustnost (zpráv/s)` = significant_text(costs$notes_per_second),
    `Energie (J/zprávu)` = significant_text(costs$joules_per_note),
    `Cena (Kč/mil. zpráv)` = significant_text(costs$cost_czk_per_note * 1e6),
    check.names = FALSE
  )
}

write_extraction_costs_report <- function(costs_dir, out_dir) {
  path <- file.path(costs_dir, "costs.parquet")
  costs <- read_extraction_costs(path)
  measurements <- file.path(costs_dir, paste0(costs$method, "-", costs$device, ".json"))
  for (i in seq_len(nrow(costs))) {
    ensure_digest(measurements[i], costs$costs_sha256[[i]], "costs_sha256")
  }
  table <- extraction_costs_table(costs)
  output <- file.path(out_dir, "extraction-costs.tex")
  export_with_sidecars(output, c(path, measurements), character(), function() {
    export_table(table, col.names = names(table), align = "llrrrrr",
                 label = "extraction-costs", widths = c(23, 9, 13, 13, 14, 14, 14),
                 dir = out_dir, indent = FALSE)
  })
}
