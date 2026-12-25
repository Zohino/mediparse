FEATURE_IMPORTANCE_COLUMNS <- c(
  row_id = "VARCHAR", diagnosis = "VARCHAR", rank = "BIGINT", feature = "VARCHAR",
  influence = "DOUBLE", influence_min = "DOUBLE", influence_max = "DOUBLE",
  weight = "DOUBLE", weight_min = "DOUBLE", weight_max = "DOUBLE",
  notes = "BIGINT", evaluated_notes = "BIGINT",
  evaluation_manifest_sha256 = "VARCHAR", metrics_sha256 = "VARCHAR",
  dataset_sha256 = "VARCHAR", split_sha256 = "VARCHAR"
)

read_feature_importance <- function(path) read_contract_table(path, FEATURE_IMPORTANCE_COLUMNS)

feature_importance_table <- function(data, labels) {
  data <- data[data$rank <= 5, ]
  interval <- function(field, formatter) {
    paste0(formatter(data[[field]]), " [", formatter(data[[paste0(field, "_min")]]),
           "; ", formatter(data[[paste0(field, "_max")]]), "]")
  }
  data.frame(
    Diagnóza = ifelse(duplicated(data$diagnosis), "", labels[data$diagnosis]),
    Příznak = data$feature,
    `Vliv [rozsah foldů]` = interval("influence", significant_text),
    `Váha [rozsah foldů]` = interval("weight", function(x) signed_text(x, significant_text)),
    `Podíl zpráv (%)` = percent_text(data$notes, data$evaluated_notes),
    check.names = FALSE
  )
}

feature_importance_figure <- function(data, labels) {
  data$diagnóza <- factor(labels[data$diagnosis], levels = unname(labels))
  data$key <- factor(paste(data$diagnosis, data$feature, sep = "|"),
                     levels = rev(unique(paste(data$diagnosis, data$feature, sep = "|"))))
  data$direction <- factor(ifelse(data$weight < 0, "snižuje skóre", "zvyšuje skóre"),
                           levels = c("zvyšuje skóre", "snižuje skóre"))
  data$signed_influence <- sign(data$weight) * data$influence
  ggplot2::ggplot(data, ggplot2::aes(x = signed_influence, y = key, fill = direction)) +
    ggplot2::geom_vline(xintercept = 0, linewidth = 0.3) +
    ggplot2::geom_col() +
    ggplot2::geom_segment(ggplot2::aes(x = sign(weight) * influence_min,
                                      xend = sign(weight) * influence_max, yend = key),
                          linewidth = 0.6, colour = "grey30") +
    ggplot2::facet_wrap(~diagnóza, ncol = 2, scales = "free") +
    ggplot2::scale_y_discrete(labels = function(x) sub("^[^|]+\\|", "", x)) +
    ggplot2::scale_x_continuous(labels = function(x) signed_text(x, significant_text)) +
    ggplot2::labs(x = "Vliv na skóre [rozsah foldů]", y = NULL, fill = NULL) +
    theme_thesis() + ggplot2::theme(legend.position = "bottom")
}

write_feature_importance_report <- function(experiment_dir, out_dir, candidates_path, row_id = "en-classical") {
  row_dir <- file.path(experiment_dir, row_id)
  path <- file.path(row_dir, "feature_importance.parquet")
  manifest_path <- file.path(row_dir, "feature_importance_manifest.json")
  data <- read_feature_importance(path)
  manifest <- jsonlite::fromJSON(manifest_path, simplifyVector = FALSE)
  ensure_manifest_strings(manifest, "importance_sha256", manifest_path)
  ensure_digest(path, manifest$importance_sha256, "importance_sha256")
  evaluations <- ensure_runs_lineage(data, experiment_dir)
  diagnoses <- unique(data$diagnosis)
  labels <- stats::setNames(diagnosis_labels(diagnoses, candidates_path), diagnoses)
  table <- feature_importance_table(data, labels)
  outputs <- file.path(out_dir, c("feature-importance.tex", "feature-importance.pdf"))
  export_with_sidecars(outputs, c(path, manifest_path), evaluations, function() {
    export_table(table, col.names = names(table), align = "lllrr", code = "Příznak",
                 label = "feature-importance", widths = c(15, 25, 23, 24, 13),
                 dir = out_dir, indent = FALSE)
    export_figure(feature_importance_figure(data, labels), height_cm = 22,
                  label = "feature-importance", dir = out_dir)
  })
}
