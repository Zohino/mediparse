EXTRACTION_METRIC_COLUMNS <- c(
  text = "BIGINT", reference = "BIGINT", both = "BIGINT",
  precision = "DOUBLE", recall = "DOUBLE", f1 = "DOUBLE"
)
EXTRACTION_DIMENSIONS <- c(method = "VARCHAR", statuses = "VARCHAR", era = "VARCHAR")
EXTRACTION_SUMMARY_COLUMNS <- c(
  EXTRACTION_DIMENSIONS, scope = "VARCHAR", category = "VARCHAR", EXTRACTION_METRIC_COLUMNS
)
EXTRACTION_ENTITIES_COLUMNS <- c(
  EXTRACTION_DIMENSIONS, category = "VARCHAR", entity_class = "VARCHAR", entity = "VARCHAR",
  selected = "BOOLEAN", classified = "BOOLEAN", EXTRACTION_METRIC_COLUMNS
)
EXTRACTION_OVERLAPS_COLUMNS <- c(
  scope = "VARCHAR", category = "VARCHAR", methods = "VARCHAR", coded = "BOOLEAN", pairs = "BIGINT"
)
EXTRACTION_NULLABLE <- c("era", "precision", "recall", "f1")
EXTRACTION_METHOD_LABELS <- c(rules = "Pravidla", `stanza-i2b2` = "Stanza",
                              `clinical-mobilebert` = "ClinicalMobileBERT")

read_extraction_summary <- function(path) {
  read_contract_table(path, EXTRACTION_SUMMARY_COLUMNS, EXTRACTION_NULLABLE)
}
read_extraction_entities <- function(path) {
  read_contract_table(path, EXTRACTION_ENTITIES_COLUMNS, EXTRACTION_NULLABLE)
}
read_extraction_overlaps <- function(path) {
  read_contract_table(path, EXTRACTION_OVERLAPS_COLUMNS, "coded")
}

extraction_metric_cells <- function(data) {
  data.frame(Přesnost = metric_text(data$precision), Úplnost = metric_text(data$recall),
             F1 = metric_text(data$f1), check.names = FALSE)
}

extraction_agreement_table <- function(summary, labels) {
  data <- summary[summary$statuses == "counted" & is.na(summary$era), ]
  data <- data[order(match(data$category, names(labels)), match(data$method, names(EXTRACTION_METHOD_LABELS))), ]
  chosen <- data[data$scope == "selected", ]
  candidates <- data[data$scope == "candidates", ]
  key <- function(rows) paste(rows$category, rows$method)
  candidates <- candidates[match(key(chosen), key(candidates)), ]
  selected_cells <- extraction_metric_cells(chosen)
  candidate_cells <- extraction_metric_cells(candidates)
  names(selected_cells) <- paste(names(selected_cells), "vybrané")
  names(candidate_cells) <- paste(names(candidate_cells), "všechny")
  cbind(data.frame(Kategorie = unname(labels[chosen$category]),
                   Cesta = unname(EXTRACTION_METHOD_LABELS[chosen$method])),
        selected_cells, candidate_cells)
}

extraction_diagnoses_table <- function(entities, labels) {
  data <- entities[entities$classified & entities$statuses == "counted" & is.na(entities$era), ]
  data <- data[order(match(data$entity, names(labels)), match(data$method, names(EXTRACTION_METHOD_LABELS))), ]
  cbind(data.frame(Diagnóza = unname(labels[data$entity]), Cesta = unname(EXTRACTION_METHOD_LABELS[data$method]),
                   Nálezy = number_text(data$text), Kódy = number_text(data$reference)),
        extraction_metric_cells(data))
}

extraction_overlaps_table <- function(overlaps, labels) {
  data <- overlaps[overlaps$scope == "selected", ]
  methods <- names(EXTRACTION_METHOD_LABELS)
  method_groups <- unlist(lapply(seq_along(methods), function(size) {
    utils::combn(methods, size, FUN = function(group) paste(group, collapse = "+"))
  }), use.names = FALSE)
  groups <- split(data, list(factor(data$methods, c(method_groups, "")),
                             factor(data$category, names(labels))), drop = TRUE)
  parts <- lapply(groups, function(group) {
    methods <- group$methods[1]
    category <- group$category[1]
    total <- sum(group$pairs)
    rules_total <- sum(data$pairs[data$category == category & nzchar(data$methods)])
    coded <- if (all(is.na(group$coded))) NA_real_ else sum(group$pairs[group$coded])
    data.frame(
      Kategorie = unname(labels[category]),
      Skupina = if (!nzchar(methods)) "Jen v tabulce" else paste(
        EXTRACTION_METHOD_LABELS[strsplit(methods, "+", fixed = TRUE)[[1]]], collapse = " + "),
      Dvojice = number_text(total),
      `Z nálezů pravidel (%)` = if (nzchar(methods)) percent_text(total, rules_total) else "–",
      `S kódem (%)` = if (nzchar(methods)) percent_text(coded, total) else "–",
      check.names = FALSE
    )
  })
  do.call(rbind, parts)
}

extraction_sensitivity_table <- function(summary, labels) {
  data <- summary[summary$scope == "selected", ]
  variants <- list(
    Hlavní = data$method == "rules" & data$statuses == "counted" & is.na(data$era),
    `Jen tvrzené` = data$method == "rules" & data$statuses == "affirmed" & is.na(data$era),
    `ICD-9` = data$method == "rules" & data$statuses == "counted" & !is.na(data$era) & data$era == "icd9",
    `ICD-10` = data$method == "rules" & data$statuses == "counted" & !is.na(data$era) & data$era == "icd10"
  )
  parts <- lapply(names(variants), function(variant) {
    rows <- data[variants[[variant]], ]
    rows$variant <- rep(variant, nrow(rows))
    rows
  })
  data <- do.call(rbind, parts)
  data <- data[order(match(data$category, names(labels)), match(data$variant, names(variants))), ]
  cbind(data.frame(Kategorie = unname(labels[data$category]), Varianta = data$variant,
                   Nálezy = number_text(data$text)), extraction_metric_cells(data))

}

write_extraction_report <- function(evaluation_dir, out_dir, categories_path, candidates_path) {
  paths <- file.path(evaluation_dir, c("summary.parquet", "entities.parquet", "overlaps.parquet"))
  manifest_path <- file.path(evaluation_dir, "manifest.json")
  for (i in seq_along(paths)) {
    ensure_manifest_digest(manifest_path, c("summary_sha256", "entities_sha256", "overlaps_sha256")[i], paths[i])
  }
  summary <- read_extraction_summary(paths[1])
  entities <- read_extraction_entities(paths[2])
  overlaps <- read_extraction_overlaps(paths[3])
  categories <- jsonlite::fromJSON(categories_path, simplifyVector = FALSE)$categories
  labels <- vapply(categories, function(category) category$label_cs, character(1))
  diagnoses <- unique(entities$entity[entities$classified])
  diagnosis_names <- stats::setNames(diagnosis_labels(diagnoses, candidates_path), diagnoses)
  tables <- list(
    `extraction-agreement` = extraction_agreement_table(summary, labels),
    `extraction-diagnoses` = extraction_diagnoses_table(entities, diagnosis_names),
    `extraction-overlaps` = extraction_overlaps_table(overlaps, labels),
    `extraction-sensitivity` = extraction_sensitivity_table(summary, labels)
  )
  outputs <- file.path(out_dir, paste0(names(tables), ".tex"))
  export_with_sidecars(outputs, c(paths, manifest_path, categories_path, candidates_path), character(), function() {
    for (name in names(tables)) {
      table <- tables[[name]]
      widths <- switch(name, `extraction-agreement` = c(19, 17, 11, 11, 10, 11, 11, 10),
                       `extraction-diagnoses` = c(20, 20, 12, 12, 12, 12, 12),
                       `extraction-overlaps` = c(23, 29, 12, 18, 18), c(23, 29, 12, 12, 12, 12))
      export_table(table, col.names = names(table), align = paste0("ll", strrep("r", ncol(table) - 2)),
                   label = name, widths = widths, dir = out_dir, indent = FALSE)
    }
  })
}
