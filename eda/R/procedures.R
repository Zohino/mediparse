procedure_codes <- function(con) icd_codes(con, "procedures_icd", "procedure_codes_input")

procedure_ranking <- function(con, version) {
  code_ranking(con, procedure_codes(con), "d_icd_procedures", version)
}

procedure_summary <- function(con) {
  codes <- procedure_codes(con)
  row <- query_row(con, sprintf("
    SELECT count(DISTINCT note_id) AS with_procedure,
      count(DISTINCT note_id) FILTER (WHERE version = 9) AS n9,
      count(DISTINCT note_id) FILTER (WHERE version = 10) AS n10
    FROM %s
  ", codes))
  c(list(notes = era_summary(con)$notes), lapply(row, as.numeric), list(
    per_note = DBI::dbGetQuery(con, sprintf(
      "SELECT count(*)::DOUBLE AS n_codes FROM %s GROUP BY note_id ORDER BY note_id", codes
    ))
  ))
}
