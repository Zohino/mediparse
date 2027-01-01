EXTRACTION_ERROR_DIMENSIONS <- c(category = "VARCHAR", entity_class = "VARCHAR", entity = "VARCHAR")
EXTRACTION_ERRORS_COLUMNS <- c(
  EXTRACTION_ERROR_DIMENSIONS, method = "VARCHAR", outcome = "VARCHAR", cause = "VARCHAR",
  selected = "BOOLEAN", layer = "VARCHAR", pairs = "BIGINT"
)
EXTRACTION_ERROR_EXPRESSIONS_COLUMNS <- c(
  EXTRACTION_ERROR_DIMENSIONS, expression = "VARCHAR", selected = "BOOLEAN",
  pairs = "BIGINT", coded = "BIGINT", sole_pairs = "BIGINT", sole_coded = "BIGINT"
)
EXTRACTION_ERROR_CUES_COLUMNS <- c(
  EXTRACTION_ERROR_DIMENSIONS, status = "VARCHAR", cue = "VARCHAR", selected = "BOOLEAN",
  pairs = "BIGINT", coded = "BIGINT", affirmed_pairs = "BIGINT", affirmed_coded = "BIGINT"
)
EXTRACTION_ERROR_STATUS_LABELS <- c(
  negated = "Popřená", family_history = "O příbuzném", hypothetical = "Podmíněná", uncertain = "Nejistá"
)

read_extraction_errors <- function(path) {
  read_contract_table(path, EXTRACTION_ERRORS_COLUMNS, "layer")
}
read_extraction_error_expressions <- function(path) {
  read_contract_table(path, EXTRACTION_ERROR_EXPRESSIONS_COLUMNS)
}
read_extraction_error_cues <- function(path) {
  read_contract_table(path, EXTRACTION_ERROR_CUES_COLUMNS)
}

extraction_error_groups <- function(errors, labels, build) {
  data <- errors[errors$selected, ]
  keys <- unique(data[c("category", "method")])
  keys <- keys[order(match(keys$category, names(labels)), match(keys$method, names(EXTRACTION_METHOD_LABELS)),
                     keys$category, keys$method, method = "radix"), ]
  do.call(rbind, lapply(seq_len(nrow(keys)), function(i) {
    build(data[data$category == keys$category[i] & data$method == keys$method[i], ])
  }))
}

extraction_false_negatives_table <- function(errors, labels) {
  extraction_error_groups(errors, labels, function(rows) {
    data <- rows[rows$outcome == "fn", ]
    total <- sum(data$pairs)
    data.frame(
      Kategorie = unname(labels[rows$category[1]]), Cesta = unname(EXTRACTION_METHOD_LABELS[rows$method[1]]),
      Přehlédnutí = number_text(total),
      `Výraz nenalezen (%)` = percent_text(sum(data$pairs[data$cause == "no_term"]), total),
      `Model vynechal (%)` = percent_text(sum(data$pairs[data$cause == "model_missed"]), total),
      `Asertace (%)` = percent_text(sum(data$pairs[data$layer %in% "assertion"]), total),
      `Slot (%)` = percent_text(sum(data$pairs[data$layer %in% "slot"]), total), check.names = FALSE
    )
  })
}

extraction_false_positives_table <- function(errors, labels) {
  extraction_error_groups(errors, labels, function(rows) {
    do.call(rbind, lapply(c("fp", "tp"), function(outcome) {
      data <- rows[rows$outcome == outcome, ]
      total <- sum(data$pairs)
      data.frame(
        Kategorie = unname(labels[rows$category[1]]), Cesta = unname(EXTRACTION_METHOD_LABELS[rows$method[1]]),
        Nálezy = if (outcome == "fp") "Bez kódu" else "S kódem", Počet = number_text(total),
        `Nejistá (%)` = percent_text(sum(data$pairs[data$cause == "uncertain"]), total),
        `Jinde popřená (%)` = percent_text(sum(data$pairs[data$cause == "contradicted"]), total),
        `I v jiné kategorii (%)` = percent_text(sum(data$pairs[data$cause == "other_category"]), total),
        `Bez signálu (%)` = percent_text(sum(data$pairs[data$cause == "unexplained"]), total), check.names = FALSE
      )
    }))
  })
}

extraction_error_expressions_table <- function(expressions, labels) {
  data <- expressions[expressions$selected, ]
  data <- data[order(match(data$category, names(labels)), -(data$sole_pairs - data$sole_coded), data$expression, method = "radix"), ]
  indices <- unlist(lapply(unique(data$category), function(category) utils::head(which(data$category == category), 5L)), use.names = FALSE)
  data <- data[indices, , drop = FALSE]
  data.frame(
    Kategorie = unname(labels[data$category]), Výraz = data$expression,
    Dvojice = number_text(data$sole_pairs), `Bez kódu` = number_text(data$sole_pairs - data$sole_coded),
    `S kódem (%)` = percent_text(data$sole_coded, data$sole_pairs), check.names = FALSE
  )
}

extraction_error_cues_table <- function(cues) {
  data <- cues[cues$selected, ]
  keys <- unique(data[c("status", "cue")])
  rows <- do.call(rbind, lapply(seq_len(nrow(keys)), function(i) {
    group <- data[data$status == keys$status[i] & data$cue == keys$cue[i], ]
    comparable <- group[group$affirmed_pairs > 0, ]
    baseline <- if (nrow(comparable)) {
      stats::weighted.mean(comparable$affirmed_coded / comparable$affirmed_pairs, comparable$pairs)
    } else NA_real_
    data.frame(status = keys$status[i], cue = keys$cue[i], pairs = sum(group$pairs),
               coded = sum(group$coded), baseline = baseline)
  }))
  rows <- rows[order(rows$status, -rows$coded, rows$cue, method = "radix"), ]
  rows <- do.call(rbind, lapply(unique(rows$status), function(status) utils::head(rows[rows$status == status, ], 5L)))
  labels <- c(`<affix>` = "předpona nebo přípona", `<family_section>` = "oddíl rodinné anamnézy")
  data.frame(
    Stav = unname(EXTRACTION_ERROR_STATUS_LABELS[rows$status]),
    Signál = ifelse(rows$cue %in% names(labels), labels[rows$cue], rows$cue),
    Dvojice = number_text(rows$pairs), `S kódem` = number_text(rows$coded),
    `S kódem (%)` = percent_text(rows$coded, rows$pairs),
    `Tvrzené s kódem (%)` = percent_text(rows$baseline, 1), check.names = FALSE
  )
}

write_extraction_errors_report <- function(errors_dir, out_dir, categories_path) {
  paths <- file.path(errors_dir, c("errors.parquet", "expressions.parquet", "cues.parquet"))
  manifest_path <- file.path(errors_dir, "manifest.json")
  for (i in seq_along(paths)) {
    ensure_manifest_digest(manifest_path, c("errors_sha256", "expressions_sha256", "cues_sha256")[i], paths[i])
  }
  categories <- jsonlite::fromJSON(categories_path, simplifyVector = FALSE)$categories
  labels <- vapply(categories, function(category) category$label_cs, character(1))
  errors <- read_extraction_errors(paths[1])
  tables <- list(
    `extraction-false-negatives` = extraction_false_negatives_table(errors, labels),
    `extraction-false-positives` = extraction_false_positives_table(errors, labels),
    `extraction-error-expressions` = extraction_error_expressions_table(read_extraction_error_expressions(paths[2]), labels),
    `extraction-error-cues` = extraction_error_cues_table(read_extraction_error_cues(paths[3]))
  )
  outputs <- file.path(out_dir, paste0(names(tables), ".tex"))
  export_with_sidecars(outputs, c(paths, manifest_path, categories_path), character(), function() {
    for (name in names(tables)) {
      table <- tables[[name]]
      widths <- switch(name, `extraction-false-negatives` = c(20, 20, 12, 12, 12, 12, 12),
                       `extraction-false-positives` = c(16, 16, 12, 10, 11, 12, 12, 11),
                       `extraction-error-expressions` = c(22, 33, 15, 15, 15), c(16, 24, 15, 15, 15, 15))
      export_table(table, col.names = names(table), align = switch(name,
                   `extraction-false-positives` = "lllrrrrr", paste0("ll", strrep("r", ncol(table) - 2))),
                   widths = widths, label = name, dir = out_dir, indent = FALSE)
    }
  })
}
