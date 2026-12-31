UNLINKED_EXPRESSIONS_COLUMNS <- c(
  mention_type = "VARCHAR", expression = "VARCHAR", notes = "BIGINT", mentions = "BIGINT"
)
MENTION_TYPE_LABELS <- c(problem = "Problém", test = "Vyšetření", treatment = "Léčba")
UNLINKED_MODELS <- setdiff(names(EXTRACTION_METHOD_LABELS), "rules")
UNLINKED_TOP <- 10L

read_unlinked_expressions <- function(path) {
  read_contract_table(path, UNLINKED_EXPRESSIONS_COLUMNS)
}

unlinked_expressions_table <- function(expressions, notes) {
  parts <- lapply(names(MENTION_TYPE_LABELS), function(kind) {
    table <- data.frame(Typ = c(unname(MENTION_TYPE_LABELS[kind]), rep("", UNLINKED_TOP - 1L)))
    for (model in UNLINKED_MODELS) {
      rows <- expressions[[model]]
      rows <- rows[rows$mention_type == kind, ]
      rows <- rows[order(-rows$notes, rows$expression, method = "radix"), ][seq_len(UNLINKED_TOP), ]
      table[[model]] <- ifelse(is.na(rows$expression), "–", rows$expression)
      table[[paste0(model, "_notes")]] <- ifelse(
        is.na(rows$notes), "",
        sprintf("%s (%s)", number_text(rows$notes), percent_text(rows$notes, notes[[model]]))
      )
    }
    table
  })
  do.call(rbind, parts)
}

unlinked_counts_table <- function(expressions, manifests) {
  parts <- lapply(UNLINKED_MODELS, function(model) {
    rows <- expressions[[model]]
    do.call(rbind, lapply(names(MENTION_TYPE_LABELS), function(kind) {
      links <- manifests[[model]]$links[[kind]]
      public <- rows[rows$mention_type == kind, ]
      data.frame(
        Cesta = unname(EXTRACTION_METHOD_LABELS[model]),
        Typ = unname(MENTION_TYPE_LABELS[kind]),
        `Ve slovníku` = number_text(links$linked),
        `Mimo slovník` = number_text(links$unlinked),
        `Mimo slovník (%)` = percent_text(links$unlinked, links$linked + links$unlinked),
        `Zveřejněné výrazy` = number_text(nrow(public)),
        `Pokryto (%)` = percent_text(sum(public$mentions), links$unlinked),
        check.names = FALSE
      )
    }))
  })
  do.call(rbind, parts)
}

write_unlinked_expressions_report <- function(expressions_dir, out_dir) {
  paths <- file.path(expressions_dir, paste0(UNLINKED_MODELS, ".parquet"))
  manifest_paths <- file.path(expressions_dir, paste0(UNLINKED_MODELS, ".json"))
  for (i in seq_along(paths)) {
    ensure_manifest_digest(manifest_paths[i], "expressions_sha256", paths[i])
  }
  expressions <- stats::setNames(lapply(paths, read_unlinked_expressions), UNLINKED_MODELS)
  manifests <- stats::setNames(lapply(manifest_paths, function(path) {
    jsonlite::fromJSON(path, simplifyVector = FALSE)
  }), UNLINKED_MODELS)
  for (field in c("cohort_sha256", "configs_sha256")) {
    if (!identical(manifests[[1]][[field]], manifests[[2]][[field]])) {
      stop(sprintf("Manifesty výrazů nemají společný původ: %s.", field))
    }
  }
  tables <- list(
    `unlinked-expressions` = unlinked_expressions_table(
      expressions, lapply(manifests, function(manifest) manifest$notes)
    ),
    `unlinked-counts` = unlinked_counts_table(expressions, manifests)
  )
  outputs <- file.path(out_dir, paste0(names(tables), ".tex"))
  export_with_sidecars(outputs, c(paths, manifest_paths), character(), function() {
    export_table(
      tables[[1]], col.names = c("Typ", "Stanza", "Zpráv (%)", "ClinicalMobileBERT", "Zpráv (%)"),
      code = UNLINKED_MODELS, align = "llrlr", widths = c(12, 28, 16, 28, 16),
      label = names(tables)[1], dir = out_dir, indent = FALSE
    )
    export_table(
      tables[[2]], col.names = names(tables[[2]]), align = "llrrrrr",
      widths = c(23, 13, 14, 14, 11, 14, 11),
      label = names(tables)[2], dir = out_dir, indent = FALSE
    )
  })
}
