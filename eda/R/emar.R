ADMINISTRATION_SQL <- "coalesce(
  regexp_matches(lower(event_txt), 'administered|applied|started')
  AND NOT starts_with(lower(event_txt), 'not '), false)"
# Minimum stabilizuje podíl po entitách; názvy z configu nepodléhají prahu DUA.
ENTITY_MIN_COVERED <- 10L

emar_order_links <- function(con) {
  target <- "emar_order_links"
  if (target %in% DBI::dbListTables(con)) return(target)
  # Dvě rovnostní spojení dovolí hash join; OR by nad celou emar vyvolalo nested loop.
  DBI::dbExecute(con, sprintf("
    CREATE TEMP TABLE %s AS
    WITH orders AS (
      SELECT note_id, kandidat, pharmacy_id, poe_id FROM %s WHERE kandidat <> ''
    ), linked AS (
      SELECT o.note_id, o.kandidat, e.event_txt FROM orders o
      JOIN emar e ON e.pharmacy_id = o.pharmacy_id
      UNION ALL
      SELECT o.note_id, o.kandidat, e.event_txt FROM orders o
      JOIN emar e ON e.poe_id = o.poe_id
    )
    SELECT note_id, kandidat, true AS zaznam, bool_or(%s) AS podani
    FROM linked GROUP BY note_id, kandidat
  ", target, drug_rows(con), ADMINISTRATION_SQL))
  target
}

emar_covered_hadm <- function(con) {
  target <- "emar_covered_hadm"
  if (target %in% DBI::dbListTables(con)) return(target)
  DBI::dbExecute(con, sprintf("
    CREATE TEMP TABLE %s AS
    SELECT hadm_id FROM emar WHERE hadm_id IS NOT NULL
    UNION
    SELECT c.hadm_id FROM (%s) c JOIN %s l USING (note_id)
  ", target, input_corpus_sql(con), emar_order_links(con)))
  target
}

emar_coverage <- function(con) {
  DBI::dbGetQuery(con, sprintf("
    SELECT coalesce(p.anchor_year_group, %s) AS obdobi,
      count(*)::DOUBLE AS zpravy, count(h.hadm_id)::DOUBLE AS pokryte
    FROM (%s) c LEFT JOIN patients p USING (subject_id)
    LEFT JOIN %s h USING (hadm_id)
    GROUP BY obdobi ORDER BY obdobi = %s, obdobi
  ", DBI::dbQuoteString(con, UNKNOWN_PERIOD), input_corpus_sql(con),
    emar_covered_hadm(con), DBI::dbQuoteString(con, UNKNOWN_PERIOD)))
}

emar_pair_flags <- function(con, drugs) {
  target <- "emar_pair_flags"
  names <- drug_entity_names(con, drugs)
  DBI::dbExecute(con, sprintf("
    CREATE OR REPLACE TEMP TABLE %s AS
    SELECT r.note_id, n.kandidat, coalesce(p.anchor_year_group, %s) AS obdobi,
      h.hadm_id IS NOT NULL AS pokryta,
      bool_or(coalesce(l.zaznam, false)) AS zaznam,
      bool_or(coalesce(l.podani, false)) AS podani
    FROM %s r JOIN %s n ON r.kandidat = n.name
    JOIN (%s) c USING (note_id)
    LEFT JOIN patients p USING (subject_id)
    LEFT JOIN %s h USING (hadm_id)
    LEFT JOIN %s l ON r.note_id = l.note_id AND r.kandidat = l.kandidat
    WHERE r.kandidat <> ''
    GROUP BY r.note_id, n.kandidat, obdobi, pokryta
  ", target, DBI::dbQuoteString(con, UNKNOWN_PERIOD), drug_rows(con), names,
    input_corpus_sql(con), emar_covered_hadm(con), emar_order_links(con)))
  target
}

EMAR_COUNTS_SQL <- "count(*)::DOUBLE AS predpis,
  count(*) FILTER (WHERE pokryta)::DOUBLE AS pokryte,
  count(*) FILTER (WHERE pokryta AND zaznam)::DOUBLE AS zaznam,
  count(*) FILTER (WHERE pokryta AND podani)::DOUBLE AS podani"

emar_entities <- function(con, flags, drugs) {
  rows <- DBI::dbGetQuery(con, sprintf(
    "SELECT kandidat, %s FROM %s GROUP BY kandidat", EMAR_COUNTS_SQL,
    DBI::dbQuoteIdentifier(con, flags)))
  keyed_counts(rows, "kandidat", sort(names(drugs)), c("predpis", "pokryte", "zaznam", "podani"))
}

emar_periods <- function(con, flags) {
  DBI::dbGetQuery(con, sprintf(
    "SELECT obdobi, %s FROM %s GROUP BY obdobi ORDER BY obdobi = %s, obdobi",
    EMAR_COUNTS_SQL, DBI::dbQuoteIdentifier(con, flags), DBI::dbQuoteString(con, UNKNOWN_PERIOD)))
}

emar_summary <- function(entities) {
  as.data.frame(lapply(entities[c("predpis", "pokryte", "zaznam", "podani")], sum))
}

emar_events <- function(con) {
  published_categories(DBI::dbGetQuery(con, sprintf("
    SELECT DISTINCT c.note_id, e.event_txt AS kategorie FROM (%s) c
    JOIN emar e USING (hadm_id)
  ", input_corpus_sql(con))))
}
