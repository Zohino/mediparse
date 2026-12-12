DRUG_NAME_SQL <- "lower(trim(regexp_replace(%s, '\\s+', ' ', 'g')))"
DRUG_TYPES <- c("MAIN", "BASE", "ADDITIVE")

drug_rows <- function(con, table = "prescriptions", column = "drug") {
  target <- paste0("drug_rows_", table)
  if (target %in% DBI::dbListTables(con)) return(target)
  raw <- DBI::dbQuoteIdentifier(con, column)
  DBI::dbExecute(con, sprintf("
    CREATE TEMP TABLE %s AS
    SELECT note_id, %s AS raw_name, %s AS kandidat%s
    FROM (%s) corpus JOIN %s USING (hadm_id)
  ", DBI::dbQuoteIdentifier(con, target), raw, sprintf(DRUG_NAME_SQL, raw),
    if (table == "prescriptions") ", drug_type" else "", input_corpus_sql(con),
    DBI::dbQuoteIdentifier(con, table)))
  target
}

drug_pairs <- function(con, table = "prescriptions", column = "drug") {
  target <- paste0("drug_pairs_", table)
  if (target %in% DBI::dbListTables(con)) return(target)
  DBI::dbExecute(con, sprintf("
    CREATE TEMP TABLE %s AS
    SELECT DISTINCT note_id, kandidat FROM %s WHERE kandidat <> ''
  ", DBI::dbQuoteIdentifier(con, target), drug_rows(con, table, column)))
  target
}

drug_summary <- function(con) {
  rx <- drug_pairs(con)
  pharmacy <- drug_pairs(con, "pharmacy", "medication")
  row <- query_row(con, sprintf("
    SELECT
      (SELECT count(DISTINCT note_id) FROM %s) AS with_rx,
      (SELECT count(DISTINCT note_id) FROM %s) AS with_pharmacy,
      (SELECT count(DISTINCT note_id) FROM %s
        WHERE note_id NOT IN (SELECT note_id FROM %s)) AS pharmacy_without_rx,
      (SELECT count(DISTINCT raw_name) FROM %s WHERE kandidat <> '') AS raw_names,
      (SELECT count(DISTINCT kandidat) FROM %s) AS names,
      (SELECT count(DISTINCT kandidat) FROM %s) AS pharmacy_names,
      (SELECT count(*) FROM (SELECT kandidat FROM %s INTERSECT
        SELECT kandidat FROM %s) shared_names) AS shared
  ", rx, pharmacy, pharmacy, rx, drug_rows(con),
    rx, pharmacy, rx, pharmacy))
  c(list(notes = era_summary(con)$notes), lapply(row, as.numeric), list(
    per_note = DBI::dbGetQuery(con, sprintf(
      "SELECT count(*)::DOUBLE AS n_drugs FROM %s GROUP BY note_id ORDER BY note_id", rx))
  ))
}

drug_types <- function(con) {
  types <- paste(DBI::dbQuoteString(con, DRUG_TYPES), collapse = ", ")
  found <- DBI::dbGetQuery(con, sprintf("
    SELECT CASE WHEN drug_type IN (%s) THEN drug_type ELSE 'jiný nebo neuvedený' END AS typ,
      count(*)::DOUBLE AS rows, count(DISTINCT note_id)::DOUBLE AS notes
    FROM %s GROUP BY typ
  ", types, drug_rows(con)))
  keys <- c(DRUG_TYPES, "jiný nebo neuvedený")
  out <- data.frame(typ = keys, found[match(keys, found$typ), c("rows", "notes")], row.names = NULL)
  out$rows[is.na(out$rows)] <- 0
  out$notes[is.na(out$notes)] <- 0
  out
}

drug_main_share <- function(con) {
  DBI::dbGetQuery(con, sprintf("
    SELECT kandidat,
      count(*) FILTER (WHERE drug_type = 'MAIN')::DOUBLE / count(*) AS main
    FROM %s WHERE kandidat <> '' GROUP BY kandidat
  ", drug_rows(con)))
}

drug_prevalence <- function(con) {
  rows <- era_prevalence(con, drug_pairs(con))
  rows$podil <- rows$n / rows$celkem
  rows[order(-rows$n, rows$kandidat, method = "radix"), , drop = FALSE]
}

drug_published <- function(prevalence) {
  prevalence[prevalence$n >= LABEL_MIN_NOTES, , drop = FALSE]
}

drug_candidates <- function(prevalence) share_candidates(drug_published(prevalence))

drug_table <- function(rows, main) {
  data.frame(nazev = rows$kandidat, era_share_text(rows),
    main = percent_text(main$main[match(rows$kandidat, main$kandidat)], 1))
}
