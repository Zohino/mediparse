DRUG_NAME_SQL <- "lower(trim(regexp_replace(%s, '\\s+', ' ', 'g')))"
DRUG_TYPES <- c("MAIN", "BASE", "ADDITIVE")

drug_pairs <- function(con, table = "prescriptions", column = "drug") {
  target <- paste0("drug_pairs_", table)
  if (target %in% DBI::dbListTables(con)) return(target)
  name <- sprintf(DRUG_NAME_SQL, DBI::dbQuoteIdentifier(con, column))
  DBI::dbExecute(con, sprintf("
    CREATE TEMP TABLE %s AS
    SELECT DISTINCT note_id, %s AS kandidat
    FROM (%s) corpus JOIN %s USING (hadm_id)
    WHERE %s <> ''
  ", DBI::dbQuoteIdentifier(con, target), name, input_corpus_sql(con),
    DBI::dbQuoteIdentifier(con, table), name))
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
      (SELECT count(DISTINCT drug) FROM (%s) corpus JOIN prescriptions USING (hadm_id)
        WHERE %s <> '') AS raw_names,
      (SELECT count(DISTINCT kandidat) FROM %s) AS names,
      (SELECT count(DISTINCT kandidat) FROM %s) AS pharmacy_names,
      (SELECT count(*) FROM (SELECT kandidat FROM %s INTERSECT
        SELECT kandidat FROM %s) shared_names) AS shared
  ", rx, pharmacy, pharmacy, rx, input_corpus_sql(con), sprintf(DRUG_NAME_SQL, "drug"),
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
    FROM (%s) corpus JOIN prescriptions USING (hadm_id) GROUP BY typ
  ", types, input_corpus_sql(con)))
  keys <- c(DRUG_TYPES, "jiný nebo neuvedený")
  out <- data.frame(typ = keys, found[match(keys, found$typ), c("rows", "notes")], row.names = NULL)
  out$rows[is.na(out$rows)] <- 0
  out$notes[is.na(out$notes)] <- 0
  out
}

drug_main_share <- function(con) {
  name <- sprintf(DRUG_NAME_SQL, "drug")
  DBI::dbGetQuery(con, sprintf("
    SELECT %s AS kandidat,
      count(*) FILTER (WHERE drug_type = 'MAIN')::DOUBLE / count(*) AS main
    FROM (%s) corpus JOIN prescriptions USING (hadm_id)
    WHERE %s <> '' GROUP BY kandidat
  ", name, input_corpus_sql(con), name))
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
