PREVALENCE_BAND <- c(low = 0.05, high = 0.60)
REDUNDANCY_THRESHOLD <- 0.5
CODES_TABLE <- "diagnosis_codes_input"
GEMS_TABLE <- "gems_icd9_input"
CANDIDATES_TABLE <- "candidate_notes"
GROUP_KEY <- "substr(code, 1, CASE WHEN version = 9 AND starts_with(code, 'E') THEN 4 ELSE 3 END)"

SYMPTOM_PREFIXES <- list(icd9 = c("78", "79"), icd10 = "R")

CHARLSON_LABELS <- c(
  mi = "Infarkt myokardu",
  chf = "Srdeční selhání",
  pvd = "Onemocnění periferních cév",
  cevd = "Cerebrovaskulární onemocnění",
  dementia = "Demence",
  cpd = "Chronické plicní onemocnění",
  rheumd = "Revmatické onemocnění",
  pud = "Peptický vřed",
  mld = "Mírné onemocnění jater",
  diab = "Diabetes bez komplikací",
  diabwc = "Diabetes s komplikacemi",
  hp = "Hemiplegie nebo paraplegie",
  rend = "Onemocnění ledvin",
  canc = "Zhoubný nádor",
  msld = "Středně těžké až těžké onemocnění jater",
  metacanc = "Metastatický nádor",
  aids = "AIDS/HIV"
)

BAND_LABELS <- c(
  pod = "pod pásmem", v = "v pásmu", nad = "nad pásmem", nelze = "nelze posoudit"
)

candidates_path <- function() config_path("diagnosis_candidates.json")

candidate_labels <- function(keys, candidates) {
  unname(vapply(keys, function(key) candidates[[key]]$label_cs, character(1)))
}

read_candidates <- function(path) {
  raw <- jsonlite::fromJSON(path, simplifyVector = FALSE)$candidates
  lapply(raw, function(entry) {
    list(
      label_cs = entry$label_cs,
      icd9_prefixes = as.character(unlist(entry$icd9_prefixes)),
      icd10_prefixes = as.character(unlist(entry$icd10_prefixes)),
      charlson = as.character(unlist(entry$charlson)),
      kapitola = entry$kapitola,
      keywords_en = as.character(unlist(entry$keywords_en)),
      acronyms_en = as.character(unlist(entry$acronyms_en))
    )
  })
}

match_sql <- function(con, icd9, icd10) {
  sprintf(
    "coalesce(%s OR %s, false)",
    version_clause(con, 9L, icd9), version_clause(con, 10L, icd10)
  )
}

era_summary <- function(con) {
  codes <- diagnosis_codes(con)
  symptom <- match_sql(con, SYMPTOM_PREFIXES$icd9, SYMPTOM_PREFIXES$icd10)
  row <- query_row(con, sprintf("
    WITH corpus AS (%s),
    symptoms AS (
      SELECT note_id, bool_or(%s) AS symptom
      FROM %s GROUP BY note_id
    )
    SELECT
      (SELECT count(*) FROM corpus) AS notes,
      count(*) FILTER (WHERE v9 AND NOT v10) AS only9,
      count(*) FILTER (WHERE v10 AND NOT v9) AS only10,
      count(*) FILTER (WHERE v9 AND v10) AS both,
      count(*) FILTER (WHERE v9) AS n9,
      count(*) FILTER (WHERE v10) AS n10,
      count(*) FILTER (WHERE symptom) AS symptom
    FROM %s LEFT JOIN symptoms USING (note_id)
  ", input_corpus_sql(con), symptom, codes, note_eras(con, codes)))
  out <- lapply(row, as.numeric)
  out$neither <- out$notes - out$only9 - out$only10 - out$both
  out
}

keyed_counts <- function(found, key, keys, columns) {
  out <- data.frame(keys, found[match(keys, found[[key]]), columns, drop = FALSE], row.names = NULL)
  names(out)[1] <- key
  for (column in columns) out[[column]][is.na(out[[column]])] <- 0
  out
}

era_prevalence <- function(con, pairs, keys = NULL) {
  era <- era_summary(con)
  found <- DBI::dbGetQuery(con, sprintf("
    SELECT kandidat,
      count(DISTINCT p.note_id)::DOUBLE AS n,
      count(DISTINCT p.note_id) FILTER (WHERE e.v9)::DOUBLE AS n9,
      count(DISTINCT p.note_id) FILTER (WHERE e.v10)::DOUBLE AS n10
    FROM %s p LEFT JOIN %s e USING (note_id)
    GROUP BY kandidat
  ", pairs, note_eras(con, diagnosis_codes(con))))
  if (is.null(keys)) keys <- found$kandidat
  out <- keyed_counts(found, "kandidat", keys, c("n", "n9", "n10"))
  out$celkem <- rep(era$notes, nrow(out))
  out$celkem9 <- rep(era$n9, nrow(out))
  out$celkem10 <- rep(era$n10, nrow(out))
  out
}

era_share_text <- function(rows) {
  data.frame(n = number_text(rows$n), korpus = percent_text(rows$n, rows$celkem),
    icd9 = percent_text(rows$n9, rows$celkem9), icd10 = percent_text(rows$n10, rows$celkem10))
}

charlson_flags <- function(codes, map) {
  if (nrow(codes) == 0L) {
    return(NULL)
  }
  flags <- suppressMessages(comorbidity::comorbidity(
    x = codes, id = "note_id", code = "code", map = map,
    assign0 = FALSE, labelled = FALSE, tidy.codes = TRUE
  ))
  as.data.frame(flags)
}

charlson_counts <- function(con) {
  codes <- diagnosis_codes(con)
  rows <- DBI::dbGetQuery(con, sprintf("SELECT DISTINCT note_id, code, version FROM %s", codes))
  maps <- c("9" = "charlson_icd9_quan", "10" = "charlson_icd10_quan")
  flagged <- Filter(Negate(is.null), lapply(names(maps), function(version) {
    charlson_flags(rows[rows$version %in% as.integer(version), c("note_id", "code")], maps[[version]])
  }))
  counts <- vapply(names(CHARLSON_LABELS), function(category) {
    ids <- unlist(lapply(flagged, function(flags) flags$note_id[flags[[category]] == 1]))
    as.numeric(length(unique(ids)))
  }, numeric(1))
  data.frame(kategorie = names(CHARLSON_LABELS), n = unname(counts), stringsAsFactors = FALSE)
}

candidate_notes <- function(con, candidates) {
  codes <- diagnosis_codes(con)
  selects <- vapply(names(candidates), function(key) {
    entry <- candidates[[key]]
    sprintf(
      "SELECT DISTINCT %s AS kandidat, note_id, version FROM %s WHERE %s",
      DBI::dbQuoteString(con, key), codes,
      match_sql(con, entry$icd9_prefixes, entry$icd10_prefixes)
    )
  }, character(1))
  DBI::dbExecute(con, sprintf(
    "CREATE OR REPLACE TEMP TABLE %s AS %s", CANDIDATES_TABLE, paste(selects, collapse = " UNION ALL ")
  ))
  CANDIDATES_TABLE
}

candidate_prevalence <- function(con, candidates) {
  table <- candidate_notes(con, candidates)
  era <- era_summary(con)
  found <- DBI::dbGetQuery(con, sprintf("
    SELECT
      kandidat,
      count(DISTINCT note_id) AS n,
      count(DISTINCT note_id) FILTER (WHERE version = 9) AS n9,
      count(DISTINCT note_id) FILTER (WHERE version = 10) AS n10
    FROM %s GROUP BY kandidat
  ", table))
  index <- match(names(candidates), found$kandidat)
  value <- function(column) {
    out <- as.numeric(found[[column]][index])
    out[is.na(out)] <- 0
    out
  }
  data.frame(
    kandidat = names(candidates),
    n = value("n"), n9 = value("n9"), n10 = value("n10"),
    celkem = era$notes, celkem9 = era$n9, celkem10 = era$n10,
    stringsAsFactors = FALSE
  )
}

cooccurrence <- function(con, candidates) {
  table <- candidate_notes(con, candidates)
  keys <- names(candidates)
  totals <- DBI::dbGetQuery(con, sprintf(
    "SELECT kandidat, count(DISTINCT note_id) AS n_i FROM %s GROUP BY kandidat", table
  ))
  pairs <- DBI::dbGetQuery(con, sprintf("
    SELECT a.kandidat AS radek, b.kandidat AS sloupec, count(DISTINCT a.note_id) AS n_ij
    FROM %s a JOIN %s b ON a.note_id = b.note_id AND a.kandidat <> b.kandidat
    GROUP BY 1, 2
  ", table, table))
  grid <- expand.grid(radek = keys, sloupec = keys, stringsAsFactors = FALSE)
  grid <- grid[grid$radek != grid$sloupec, , drop = FALSE]
  at <- match(paste(grid$radek, grid$sloupec), paste(pairs$radek, pairs$sloupec))
  grid$n_ij <- ifelse(is.na(at), 0, as.numeric(pairs$n_ij[at]))
  grid$n_i <- ifelse(
    is.na(match(grid$radek, totals$kandidat)), 0,
    as.numeric(totals$n_i[match(grid$radek, totals$kandidat)])
  )
  grid$n_j <- ifelse(
    is.na(match(grid$sloupec, totals$kandidat)), 0,
    as.numeric(totals$n_i[match(grid$sloupec, totals$kandidat)])
  )
  rownames(grid) <- NULL
  grid
}

cooccurrence_cells <- function(co) {
  out <- co
  out$podil <- ifelse(co$n_i > 0, co$n_ij / co$n_i, NA_real_)
  out
}

band_verdict <- function(share) {
  ifelse(
    is.na(share), "nelze",
    ifelse(share < PREVALENCE_BAND[["low"]], "pod",
      ifelse(share > PREVALENCE_BAND[["high"]], "nad", "v")
    )
  )
}

candidate_verdicts <- function(published) {
  band_verdict(published$n / published$celkem)
}

preselection <- function(published) {
  verdicts <- candidate_verdicts(published)
  if (length(verdicts) == 0L || all(verdicts == "nelze")) {
    return(list(kind = "nelze"))
  }
  keys <- function(verdict) published$kandidat[verdicts == verdict]
  list(
    kind = "vyber", in_band = keys("v"), below = keys("pod"), above = keys("nad")
  )
}

uncovered_charlson <- function(counts, candidates, total) {
  if (nrow(counts) == 0L || total <= 0) {
    return(list(kind = "nelze"))
  }
  in_band <- counts$kategorie[band_verdict(counts$n / total) == "v"]
  covered <- unlist(lapply(candidates, function(entry) entry$charlson))
  list(kind = "audit", categories = setdiff(in_band, covered))
}

redundant_pairs <- function(cells) {
  known <- cells[!is.na(cells$podil), , drop = FALSE]
  if (nrow(known) == 0L) {
    return(list(kind = "nelze"))
  }
  pairs <- known[known$podil >= REDUNDANCY_THRESHOLD, c("radek", "sloupec", "podil"), drop = FALSE]
  pairs <- pairs[order(-pairs$podil, pairs$radek, pairs$sloupec), , drop = FALSE]
  rownames(pairs) <- NULL
  list(kind = "dvojice", pairs = pairs)
}

era_table <- function(era) {
  data.frame(
    ukazatel = c(
      "Zprávy vstupního korpusu", "Jen kódy ICD-9", "Jen kódy ICD-10", "Kódy obou verzí",
      "Bez kódu s platnou verzí", "Zprávy s kódem kapitoly R (780–799)"
    ),
    hodnota = c(
      number_text(c(era$notes, era$only9, era$only10, era$both, era$neither)),
      number_text(era$symptom)
    ),
    podil = c(
      percent_text(c(era$notes, era$only9, era$only10, era$both, era$neither), era$notes),
      percent_text(era$symptom, era$notes)
    ),
    stringsAsFactors = FALSE
  )
}

charlson_labelled <- function(counts) {
  out <- counts
  out$popisek <- unname(CHARLSON_LABELS[counts$kategorie])
  out
}

charlson_table <- function(published, total) {
  data.frame(
    kategorie = published$popisek,
    n = number_text(published$n),
    podil = percent_text(published$n, total),
    stringsAsFactors = FALSE
  )
}

candidate_table <- function(published, candidates) {
  verdict <- candidate_verdicts(published)
  data.frame(
    kandidat = candidate_labels(published$kandidat, candidates),
    era_share_text(published),
    pasmo = unname(BAND_LABELS[verdict]),
    stringsAsFactors = FALSE,
    row.names = NULL
  )
}

diagnosis_codes <- function(con) icd_codes(con, "diagnoses_icd", CODES_TABLE)

diagnosis_ranking <- function(con, version, prefixes = NULL, top = 20L) {
  code_ranking(con, diagnosis_codes(con), "d_icd_diagnoses", version, GROUP_KEY, prefixes, top)
}

symptom_gems <- function(con) {
  target <- "symptom_gems"
  if (target %in% DBI::dbListTables(con)) return(target)
  DBI::dbWriteTable(con, GEMS_TABLE,
    utils::read.table(project_path("resources", "icd", "2018_I9gem.txt"),
      colClasses = "character"), temporary = TRUE)
  DBI::dbExecute(con, sprintf("
    CREATE TEMP TABLE %s AS
    SELECT DISTINCT V1 AS code, substr(V2, 1, 3) AS grp FROM %s
    WHERE starts_with(V2, %s)
  ", target, GEMS_TABLE, DBI::dbQuoteString(con, SYMPTOM_PREFIXES$icd10)))
  target
}

symptom_codes <- function(con) {
  target <- "symptom_codes"
  if (target %in% DBI::dbListTables(con)) return(target)
  DBI::dbExecute(con, sprintf("
    CREATE TEMP TABLE %s AS
    SELECT note_id, code, version, substr(code, 1, 3) AS grp FROM %s WHERE %s
    UNION
    SELECT d.note_id, d.code, d.version, g.grp FROM %s d JOIN %s g USING (code)
    WHERE d.version = 9
  ", target, diagnosis_codes(con), version_clause(con, 10L, SYMPTOM_PREFIXES$icd10),
    diagnosis_codes(con), symptom_gems(con)))
  target
}

nonsymptom_codes <- function(con) {
  target <- "nonsymptom_codes"
  if (target %in% DBI::dbListTables(con)) return(target)
  DBI::dbExecute(con, sprintf("
    CREATE TEMP TABLE %s AS SELECT d.* FROM %s d
    ANTI JOIN %s s USING (note_id, code, version)
  ", target, diagnosis_codes(con), symptom_codes(con)))
  target
}

gems_missing_rows <- function(con) {
  symptom_gems(con)
  as.numeric(query_row(con, sprintf("
    SELECT count(*) AS n FROM %s WHERE %s
    AND code NOT IN (SELECT V1 FROM %s)
  ", diagnosis_codes(con), version_clause(con, 9L, SYMPTOM_PREFIXES$icd9), GEMS_TABLE))$n)
}

symptom_pairs <- function(con) {
  sprintf("(SELECT DISTINCT note_id, grp AS kandidat FROM %s)", symptom_codes(con))
}

symptom_prevalence <- function(con) {
  rows <- era_prevalence(con, symptom_pairs(con))
  labels <- diagnosis_ranking(con, 10L, SYMPTOM_PREFIXES$icd10, top = Inf)
  rows$nazev <- labels$nazev[match(rows$kandidat, labels$kod)]
  rows$nazev[is.na(rows$nazev)] <- UNKNOWN_LABEL
  rows$podil <- rows$n / rows$celkem
  ranked(rows, rows$kandidat)
}

symptom_candidates <- function(prevalence) {
  share_candidates(prevalence[prevalence$n >= LABEL_MIN_NOTES, , drop = FALSE])
}

pool_overlap <- function(con, pairs, keys, candidates) {
  found <- DBI::dbGetQuery(con, sprintf("
    WITH entities AS (SELECT DISTINCT note_id, kandidat FROM %s),
    totals AS (SELECT kandidat, count(*)::DOUBLE AS n FROM entities GROUP BY kandidat)
    SELECT e.kandidat, p.kandidat AS pool, count(DISTINCT e.note_id) / t.n AS podil
    FROM entities e JOIN %s p USING (note_id) JOIN totals t ON e.kandidat = t.kandidat
    GROUP BY e.kandidat, p.kandidat, t.n
  ", pairs, candidate_notes(con, candidates)))
  found <- found[order(-found$podil, match(found$pool, names(candidates))), , drop = FALSE]
  found <- found[found$podil >= REDUNDANCY_THRESHOLD, , drop = FALSE]
  data.frame(kandidat = keys, found[match(keys, found$kandidat), c("pool", "podil"), drop = FALSE],
    row.names = NULL)
}

pool_free_codes <- function(con, candidates) {
  target <- "pool_free_codes"
  if (target %in% DBI::dbListTables(con)) return(target)
  icd9 <- unlist(lapply(candidates, `[[`, "icd9_prefixes"), use.names = FALSE)
  icd10 <- unlist(lapply(candidates, `[[`, "icd10_prefixes"), use.names = FALSE)
  DBI::dbExecute(con, sprintf(
    "CREATE TEMP TABLE %s AS SELECT * FROM %s WHERE NOT %s",
    target, nonsymptom_codes(con), match_sql(con, icd9, icd10)
  ))
  target
}
