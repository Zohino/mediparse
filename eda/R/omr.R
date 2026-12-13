OMR_NAMES <- data.frame(
  result_name = c("Blood Pressure", "Blood Pressure Sitting", "Blood Pressure Lying",
    "Blood Pressure Standing", "Blood Pressure Standing (1 min)",
    "Blood Pressure Standing (3 mins)", "Weight (Lbs)", "Weight", "Height (Inches)",
    "Height", "BMI (kg/m2)", "BMI", "eGFR"),
  mereni = c(rep("krevní tlak", 6), rep("hmotnost", 2), rep("výška", 2), rep("BMI", 2), "eGFR")
)
OMR_MEASURES <- unique(OMR_NAMES$mereni)
OTHER_OMR <- "jiná hodnota"
PRE_ADMISSION_DAYS <- 30L

omr_rows <- function(con) {
  target <- "omr_rows"
  if (target %in% DBI::dbListTables(con)) return(target)
  DBI::dbWriteTable(con, "omr_dictionary", OMR_NAMES, temporary = TRUE)
  DBI::dbExecute(con, sprintf("
    CREATE TEMP TABLE %s AS
    SELECT o.subject_id, coalesce(d.result_name, %s) AS result_name, d.mereni,
      TRY_CAST(split_part(result_value, '/', 1) AS DOUBLE) AS value,
      TRY_CAST(chartdate AS DATE) AS chartdate
    FROM omr o LEFT JOIN omr_dictionary d ON o.result_name = d.result_name
    WHERE o.subject_id IN (SELECT subject_id FROM (%s) corpus)
  ", target, DBI::dbQuoteString(con, OTHER_OMR), input_corpus_sql(con)))
  target
}

omr_names <- function(con) {
  # Kvantil z méně než deseti řádků je téměř hodnotou jednoho měření.
  filter <- sprintf("FILTER (WHERE mereni IS NOT NULL AND name_rows >= %d)", LABEL_MIN_NOTES)
  found <- DBI::dbGetQuery(con, sprintf("
    WITH counted AS (
      SELECT *, count(*) OVER (PARTITION BY result_name) AS name_rows FROM %s
    )
    SELECT result_name, any_value(mereni) AS mereni, count(*)::DOUBLE AS rows,
      count(value)::DOUBLE / count(*) AS parsed,
      quantile_cont(value, 0.5) %s AS median,
      quantile_cont(value, 0.25) %s AS q1, quantile_cont(value, 0.75) %s AS q3
    FROM counted GROUP BY result_name
  ", omr_rows(con), filter, filter, filter))
  found[stats::na.omit(match(c(OMR_NAMES$result_name, OTHER_OMR), found$result_name)), , drop = FALSE]
}

omr_pairs <- function(con, window) {
  condition <- switch(window,
    hospitalizace = "chartdate BETWEEN admit_date AND disch_date",
    okno30 = sprintf("chartdate BETWEEN admit_date - %d AND disch_date", PRE_ADMISSION_DAYS),
    kdykoli = "true",
    stop("Neznámé okno měření: ", window)
  )
  target <- paste0("omr_pairs_", window)
  if (target %in% DBI::dbListTables(con)) return(target)
  DBI::dbExecute(con, sprintf("
    CREATE TEMP TABLE %s AS
    SELECT DISTINCT note_id, mereni AS kandidat
    FROM %s JOIN %s USING (subject_id)
    WHERE mereni IS NOT NULL AND (%s)
  ", target, admission_notes(con), omr_rows(con), condition))
  target
}

omr_prevalence <- function(con) {
  rows <- era_prevalence(con, omr_pairs(con, "hospitalizace"), keys = OMR_MEASURES)
  rows$podil <- rows$n / rows$celkem
  rows$okno30 <- era_prevalence(con, omr_pairs(con, "okno30"), keys = OMR_MEASURES)$n
  rows$kdykoli <- era_prevalence(con, omr_pairs(con, "kdykoli"), keys = OMR_MEASURES)$n
  rows
}

omr_table <- function(rows) {
  data.frame(mereni = rows$kandidat, era_share_text(rows),
    okno30 = percent_text(rows$okno30, rows$celkem),
    kdykoli = percent_text(rows$kdykoli, rows$celkem))
}

window_gain_text <- function(rows, notes) {
  paste0(rows$kandidat, ": od 30 dní před přijetím +",
    percent_text(rows$okno30 - rows$n, notes), " procentního bodu, kdykoli +",
    percent_text(rows$kdykoli - rows$n, notes), " procentního bodu proti hospitalizaci",
    collapse = "; ")
}
