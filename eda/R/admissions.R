ADMISSION_TYPES <- c(
  "AMBULATORY OBSERVATION", "DIRECT EMER.", "DIRECT OBSERVATION", "ELECTIVE",
  "EU OBSERVATION", "EW EMER.", "OBSERVATION ADMIT", "SURGICAL SAME DAY ADMISSION", "URGENT"
)
HIDDEN_LABEL <- paste0("jiná hodnota (méně než ", LABEL_MIN_NOTES, " zpráv)")
DEATH_WINDOW_DAYS <- 365L

admission_notes <- function(con) {
  target <- "admission_notes"
  if (target %in% DBI::dbListTables(con)) return(target)
  DBI::dbExecute(con, sprintf("
    CREATE TEMP TABLE %s AS
    WITH joined AS (
      SELECT c.note_id, c.subject_id, admission_type, admission_location, discharge_location,
        TRY_CAST(admittime AS TIMESTAMP) AS admitted,
        TRY_CAST(dischtime AS TIMESTAMP) AS discharged,
        coalesce(hospital_expire_flag = '1', false) AS died_in_hospital,
        TRY_CAST(dod AS DATE) AS death_date
      FROM (%s) c LEFT JOIN admissions a ON c.hadm_id = a.hadm_id
      LEFT JOIN patients p ON c.subject_id = p.subject_id
    )
    SELECT note_id, subject_id, admission_type, admission_location, discharge_location,
      CAST(admitted AS DATE) AS admit_date, CAST(discharged AS DATE) AS disch_date,
      CASE WHEN discharged >= admitted THEN epoch(discharged - admitted) / 86400 END AS los,
      died_in_hospital,
      coalesce(NOT died_in_hospital AND death_date BETWEEN CAST(discharged AS DATE)
        AND CAST(discharged AS DATE) + %d, false) AS died_after
    FROM joined
  ", target, input_corpus_sql(con), DEATH_WINDOW_DAYS))
  target
}

admission_summary <- function(con) {
  table <- admission_notes(con)
  counts <- query_row(con, sprintf("
    SELECT count(*) AS notes,
      count(*) FILTER (WHERE los IS NULL) AS los_missing,
      count(*) FILTER (WHERE died_in_hospital) AS died_in_hospital,
      count(*) FILTER (WHERE died_after) AS died_after FROM %s
  ", table))
  c(lapply(counts, as.numeric), list(los = DBI::dbGetQuery(con, sprintf(
    "SELECT los FROM %s WHERE los IS NOT NULL ORDER BY los", table))$los))
}

admission_categories <- function(con) {
  attributes <- c("Typ přijetí" = "admission_type", "Odkud" = "admission_location",
    "Kam" = "discharge_location")
  do.call(rbind, lapply(names(attributes), function(attribute) {
    column <- attributes[[attribute]]
    rows <- DBI::dbGetQuery(con, sprintf(
      "SELECT %s AS kategorie, count(*)::DOUBLE AS n FROM %s GROUP BY 1",
      column, admission_notes(con)))
    public <- !is.na(rows$kategorie) & (rows$n >= LABEL_MIN_NOTES |
      (column == "admission_type" & rows$kategorie %in% ADMISSION_TYPES))
    known <- rows[public, , drop = FALSE]
    known <- known[order(-known$n, known$kategorie, method = "radix"), , drop = FALSE]
    bins <- data.frame(kategorie = c(HIDDEN_LABEL, UNKNOWN_LABEL),
      n = c(sum(rows$n[!public & !is.na(rows$kategorie)]), sum(rows$n[is.na(rows$kategorie)])))
    out <- rbind(known, bins[bins$n > 0, , drop = FALSE])
    data.frame(atribut = rep(attribute, nrow(out)), out, row.names = NULL)
  }))
}
