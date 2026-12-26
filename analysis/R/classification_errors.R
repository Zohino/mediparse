MENTION_ERRORS_COLUMNS <- c(
  row_id = "VARCHAR", diagnosis = "VARCHAR", outcome = "VARCHAR", mention = "VARCHAR",
  notes = "BIGINT", evaluation_manifest_sha256 = "VARCHAR", metrics_sha256 = "VARCHAR",
  dataset_sha256 = "VARCHAR", split_sha256 = "VARCHAR"
)
VARIANT_ERRORS_COLUMNS <- c(
  row_id = "VARCHAR", diagnosis = "VARCHAR", variant = "VARCHAR", outcome = "VARCHAR",
  notes = "BIGINT", evaluation_manifest_sha256 = "VARCHAR", metrics_sha256 = "VARCHAR",
  dataset_sha256 = "VARCHAR", split_sha256 = "VARCHAR"
)

read_classification_errors <- function(path) read_contract_table(path, MENTION_ERRORS_COLUMNS)
read_variant_errors <- function(path) read_contract_table(path, VARIANT_ERRORS_COLUMNS)

classification_errors_table <- function(counts, row_ids, labels, outcome) {
  parts <- list()
  for (diagnosis in names(labels)) {
    for (row_id in row_ids) {
      data <- counts[counts$diagnosis == diagnosis & counts$row_id == row_id, ]
      selected <- data[data$outcome == outcome, ]
      total <- sum(selected$notes)
      count <- function(statuses) sum(selected$notes[selected$mention %in% statuses])
      part <- data.frame(
        Diagnóza = if (row_id == row_ids[1]) labels[[diagnosis]] else "",
        Model = row_id, Počet = number_text(total),
        `Bez zmínky (%)` = percent_text(count("absent"), total),
        `Popřená, cizí či podmíněná (%)` = percent_text(count(c("negated", "family_history", "hypothetical")), total),
        `Nejistá (%)` = percent_text(count("uncertain"), total),
        `Tvrzená (%)` = percent_text(count("affirmed"), total),
        check.names = FALSE
      )
      names(part)[3] <- toupper(outcome)
      if (outcome == "fp") {
        tp <- sum(data$notes[data$outcome == "tp"])
        part[["Přesnost (dolní–horní)"]] <- paste0(
          metric_text(tp / (tp + total)), "–",
          metric_text((tp + count(c("affirmed", "uncertain"))) / (tp + total))
        )
      }
      parts[[length(parts) + 1L]] <- part
    }
  }
  do.call(rbind, parts)
}

# Přepis zahrnuje varianty i opravy překlepů; rozdíl není čistým účinkem zkratek.
variant_errors_table <- function(variants, mentions, labels) {
  full <- variants[variants$row_id == "en-classical", ]
  without <- variants[variants$row_id == "en-classical-novariants", ]
  affirmed <- mentions[mentions$row_id == "en-classical" & mentions$mention == "affirmed", ]
  parts <- lapply(unique(full$variant), function(variant) {
    data <- full[full$variant == variant, ]
    reference <- without[without$variant == variant, ]
    diagnosis <- unique(data$diagnosis)
    all_affirmed <- affirmed[affirmed$diagnosis == diagnosis, ]
    data.frame(
      Diagnóza = labels[[diagnosis]], Varianta = variant,
      Zprávy = number_text(sum(data$notes)),
      `S kódem (%)` = percent_text(sum(data$notes[data$outcome %in% c("tp", "fn")]), sum(data$notes)),
      `S kódem u tvrzených (%)` = percent_text(sum(all_affirmed$notes[all_affirmed$outcome %in% c("tp", "fn")]), sum(all_affirmed$notes)),
      `FP s přepisem` = number_text(sum(data$notes[data$outcome == "fp"])),
      `FP bez přepisu` = number_text(sum(reference$notes[reference$outcome == "fp"])),
      `FN s přepisem` = number_text(sum(data$notes[data$outcome == "fn"])),
      `FN bez přepisu` = number_text(sum(reference$notes[reference$outcome == "fn"])),
      check.names = FALSE
    )
  })
  do.call(rbind, parts)
}

write_classification_errors_report <- function(experiment_dir, out_dir, candidates_path) {
  paths <- file.path(experiment_dir, c("classification_errors.parquet", "variant_errors.parquet", "quality.parquet"))
  mentions <- read_classification_errors(paths[1])
  variants <- read_variant_errors(paths[2])
  quality <- read_quality(paths[3])
  manifests <- file.path(experiment_dir, c("classification_errors_manifest.json", "quality_manifest.json"))
  ensure_manifest_digest(manifests[1], "mentions_sha256", paths[1])
  ensure_manifest_digest(manifests[1], "variants_sha256", paths[2])
  ensure_manifest_digest(manifests[2], "quality_sha256", paths[3])
  evaluations <- unique(unlist(lapply(list(mentions, variants, quality), ensure_runs_lineage,
                                      experiment_dir = experiment_dir), use.names = FALSE))
  row_ids <- unique(quality$row_id[is.na(quality$baseline_row_id)])
  if (!all(row_ids %in% mentions$row_id) || !"en-classical" %in% mentions$row_id ||
      !all(c("en-classical", "en-classical-novariants") %in% variants$row_id)) {
    stop("Tabulky rozboru chyb nemají všechny potřebné row_id.")
  }
  diagnoses <- unique(mentions$diagnosis)
  labels <- stats::setNames(diagnosis_labels(diagnoses, candidates_path), diagnoses)
  tables <- list(
    `false-positives` = classification_errors_table(mentions, row_ids, labels, "fp"),
    `false-negatives` = classification_errors_table(mentions, row_ids, labels, "fn"),
    `true-positives` = classification_errors_table(mentions, row_ids, labels, "tp"),
    `variant-errors` = variant_errors_table(variants, mentions, labels)
  )
  outputs <- file.path(out_dir, paste0(names(tables), ".tex"))
  export_with_sidecars(outputs, c(paths, manifests, candidates_path), evaluations, function() {
    for (name in names(tables)) {
      table <- tables[[name]]
      export_table(table, col.names = names(table), align = paste0("ll", strrep("r", ncol(table) - 2)),
                   code = if (name == "variant-errors") "Varianta" else character(),
                   label = name,
                   widths = switch(name, `variant-errors` = c(15, 9, 8, 10, 14, 11, 11, 11, 11),
                                   `false-positives` = c(14, 18, 5, 10, 15, 9, 10, 19),
                                   c(17, 20, 6, 14, 17, 13, 13)),
                   dir = out_dir, indent = FALSE)
    }
  })
}

write_normalization_report <- function(experiment_dir, out_dir, candidates_path) {
  path <- file.path(experiment_dir, "normalization_quality.parquet")
  manifest_path <- file.path(experiment_dir, "normalization_quality_manifest.json")
  quality <- read_quality(path)
  ensure_manifest_digest(manifest_path, "quality_sha256", path)
  evaluations <- ensure_runs_lineage(quality, experiment_dir)
  diagnoses <- unique(quality$diagnosis[!is.na(quality$diagnosis)])
  labels <- stats::setNames(diagnosis_labels(diagnoses, candidates_path), diagnoses)
  table <- model_differences_table(quality)
  outputs <- file.path(out_dir, c("normalization-effect.tex", "normalization-effect.pdf"))
  export_with_sidecars(outputs, c(path, manifest_path, candidates_path), evaluations, function() {
    export_table(table, col.names = names(table), align = "lrrrr", label = "normalization-effect",
                 widths = c(30, 20, 10, 20, 20), dir = out_dir, indent = FALSE)
    export_figure(model_differences_figure(quality, labels),
                  height_cm = 2 + 6 * ceiling(length(unique(pair_keys(quality[!is.na(quality$baseline_row_id), ]))) / 2),
                  label = "normalization-effect", dir = out_dir)
  })
}
