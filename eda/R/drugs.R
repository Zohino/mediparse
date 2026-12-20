DRUG_NAME_SQL <- "lower(trim(regexp_replace(%s, '\\s+', ' ', 'g')))"
DRUG_TYPES <- c("MAIN", "BASE", "ADDITIVE")
OTHER_TYPE <- "jiný nebo neuvedený"

drug_rows <- function(con, table = "prescriptions", column = "drug") {
  target <- paste0("drug_rows_", table)
  if (target %in% DBI::dbListTables(con)) return(target)
  raw <- DBI::dbQuoteIdentifier(con, column)
  DBI::dbExecute(con, sprintf("
    CREATE TEMP TABLE %s AS
    SELECT note_id, %s AS raw_name, %s AS kandidat%s
    FROM (%s) corpus JOIN %s USING (hadm_id)
  ", DBI::dbQuoteIdentifier(con, target), raw, sprintf(DRUG_NAME_SQL, raw),
    if (table == "prescriptions") ", drug_type, pharmacy_id, poe_id" else "", input_corpus_sql(con),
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
    SELECT CASE WHEN drug_type IN (%s) THEN drug_type ELSE %s END AS typ,
      count(*)::DOUBLE AS rows, count(DISTINCT note_id)::DOUBLE AS notes
    FROM %s GROUP BY typ
  ", types, DBI::dbQuoteString(con, OTHER_TYPE), drug_rows(con)))
  keyed_counts(found, "typ", c(DRUG_TYPES, OTHER_TYPE), c("rows", "notes"))
}

drug_main_share <- function(con) {
  DBI::dbGetQuery(con, sprintf("
    SELECT kandidat,
      count(*) FILTER (WHERE drug_type = %s)::DOUBLE / count(*) AS main
    FROM %s WHERE kandidat <> '' GROUP BY kandidat
  ", DBI::dbQuoteString(con, DRUG_TYPES[1]), drug_rows(con)))
}

drug_prevalence <- function(con) {
  rows <- era_prevalence(con, drug_pairs(con))
  rows$podil <- rows$n / rows$celkem
  ranked(rows, rows$kandidat)
}

drug_published <- function(prevalence) {
  prevalence[prevalence$n >= LABEL_MIN_NOTES, , drop = FALSE]
}

drug_candidates <- function(prevalence) share_candidates(drug_published(prevalence))

drug_table <- function(rows) {
  data.frame(nazev = rows$kandidat, era_share_text(rows),
    main = percent_text(rows$main, 1))
}

DRUG_NAME_COLUMNS <- c(name = "VARCHAR", entity = "VARCHAR")

drug_entity_names <- function(con) {
  path <- file.path(eda_cache_dir(), "drug_names.parquet")
  if (!file.exists(path)) {
    stop(sprintf("Soubor %s neexistuje; spusťte nástroj mediparse-eda-drug-names.", path))
  }
  mapping <- read_contract_table(path, DRUG_NAME_COLUMNS)
  names(mapping) <- c("name", "kandidat")
  DBI::dbWriteTable(con, "drug_entity_names", mapping, temporary = TRUE, overwrite = TRUE)
  "drug_entity_names"
}

drug_entity_pairs <- function(con) {
  entity_names <- drug_entity_names(con)
  sprintf("(SELECT DISTINCT p.note_id, n.kandidat FROM %s p
    JOIN %s n ON p.raw_name = n.name)", drug_rows(con), entity_names)
}
