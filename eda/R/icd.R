ERA_RATIO <- 1.5

version_clause <- function(con, version, prefixes) {
  if (length(prefixes) == 0L) {
    return("false")
  }
  starts <- sprintf("starts_with(code, %s)", DBI::dbQuoteString(con, prefixes))
  sprintf("(version = %d AND (%s))", version, paste(starts, collapse = " OR "))
}

icd_codes <- function(con, source, target) {
  if (target %in% DBI::dbListTables(con)) {
    return(target)
  }
  DBI::dbExecute(con, sprintf("
    CREATE TEMP TABLE %s AS
    WITH corpus AS (%s)
    SELECT DISTINCT
      c.note_id,
      c.hadm_id,
      upper(trim(i.icd_code)) AS code,
      TRY_CAST(i.icd_version AS INTEGER) AS version
    FROM corpus c
    JOIN %s i ON i.hadm_id = c.hadm_id
    WHERE i.icd_code IS NOT NULL
  ", target, input_corpus_sql(con), source))
  target
}

note_eras <- function(con, codes) {
  target <- paste0(codes, "_eras")
  if (target %in% DBI::dbListTables(con)) return(target)
  DBI::dbExecute(con, sprintf("
    CREATE TEMP TABLE %s AS
    SELECT note_id,
      coalesce(bool_or(version = 9), false) AS v9,
      coalesce(bool_or(version = 10), false) AS v10
    FROM %s GROUP BY note_id
  ", target, codes))
  target
}

GROUP_SQL <- "
  WITH scoped AS (
    SELECT note_id, code, version, %s AS grp
    FROM %s WHERE version = %d AND %s
  ),
  full_codes AS (
    SELECT grp, code, count(DISTINCT note_id) AS n_code
    FROM scoped GROUP BY ALL
  ),
  headline AS (
    SELECT grp, code,
      row_number() OVER (PARTITION BY grp ORDER BY n_code DESC, code) AS place
    FROM full_codes
    WHERE n_code >= %d
  ),
  titles AS (
    SELECT upper(trim(icd_code)) AS code, min(long_title) AS title
    FROM %s
    WHERE TRY_CAST(icd_version AS INTEGER) = %d
    GROUP BY 1
  ),
  groups AS (
    SELECT grp, count(DISTINCT note_id) AS n FROM scoped GROUP BY 1
  )
  SELECT
    g.grp AS kod,
    t.title AS nazev,
    g.n AS n,
    (SELECT count(DISTINCT note_id) FROM %s WHERE version = %d) AS total
  FROM groups g
  LEFT JOIN headline h ON h.grp = g.grp AND h.place = 1
  LEFT JOIN titles t ON t.code = h.code
"

code_ranking <- function(con, codes, dictionary, version, group_key = "code", prefixes = NULL, top = 20L) {
  filter <- if (length(prefixes) == 0L) "true" else version_clause(con, version, prefixes)
  rows <- DBI::dbGetQuery(con, sprintf(
    GROUP_SQL, group_key, codes, as.integer(version), filter, LABEL_MIN_NOTES, dictionary,
    as.integer(version), codes, as.integer(version)
  ))
  rows$n <- as.numeric(rows$n)
  rows$total <- as.numeric(rows$total)
  rows <- rows[rows$n >= LABEL_MIN_NOTES, , drop = FALSE]
  rows <- ranked(rows, rows$kod)
  rows <- utils::head(rows, top)
  data.frame(
    kod = rows$kod,
    nazev = ifelse(is.na(rows$nazev), UNKNOWN_LABEL, rows$nazev),
    n = rows$n,
    podil = rows$n / rows$total,
    stringsAsFactors = FALSE
  )
}

era_gaps <- function(published) {
  share9 <- published$n9 / published$celkem9
  share10 <- published$n10 / published$celkem10
  known <- !is.na(share9) & !is.na(share10)
  if (!any(known)) {
    return(list(kind = "nelze"))
  }
  gap <- known & pmax(share9, share10) > ERA_RATIO * pmin(share9, share10)
  gap[is.na(gap)] <- FALSE
  list(
    kind = "rozdily",
    gaps = data.frame(
      kandidat = published$kandidat[gap], podil9 = share9[gap], podil10 = share10[gap],
      stringsAsFactors = FALSE
    )
  )
}

ranking_table <- function(ranking) {
  data.frame(
    kod = ranking$kod,
    nazev = ranking$nazev,
    n = number_text(ranking$n),
    podil = percent_text(ranking$podil, 1),
    stringsAsFactors = FALSE
  )
}

CCS_FILES <- list(
  procedures = list(icd9 = "Single_Level_CCS_2015.zip", nine = "$prref 2015.csv",
    icd10 = "ccs_pr_icd10pcs_2020_1.zip", ten = "ccs_pr_icd10pcs_2020_1.csv",
    labels = "prlabel 2014.csv"),
  diagnoses = list(icd9 = "Single_Level_CCS_2015.zip", nine = "$dxref 2015.csv",
    icd10 = "ccs_dx_icd10cm_2019_1.zip", ten = "ccs_dx_icd10cm_2019_1.csv",
    labels = "dxlabel 2015.csv")
)

read_ccs <- function(kind) {
  files <- CCS_FILES[[kind]]
  paths <- lapply(files[c("icd9", "icd10")], function(file) project_path("resources", "icd", file))
  read_member <- function(path, member, skip = 0L) {
    utils::read.csv(unz(path, member), skip = skip, colClasses = "character", check.names = FALSE)
  }
  clean <- function(x) trimws(gsub("'", "", x, fixed = TRUE))
  nine <- read_member(paths$icd9, files$nine, skip = 1L)
  ten <- read_member(paths$icd10, files$ten)
  map_rows <- function(rows, version) {
    data.frame(code = clean(rows[[1]]), version = version, kategorie = clean(rows[[2]]))
  }
  map <- rbind(map_rows(nine, 9L), map_rows(ten, 10L))
  labels <- read_member(paths$icd9, files$labels)
  labels <- data.frame(kategorie = clean(labels[[1]]), nazev = trimws(labels[[2]]))
  map <- map[nzchar(map$code), ]
  labels <- labels[grepl("^[0-9]+$", labels$kategorie), ]
  list(map = map, labels = labels,
    icd10_missing = setdiff(labels$kategorie, map$kategorie[map$version == 10L]))
}

ccs_map_table <- function(con, ccs, codes) {
  target <- paste0(codes, "_ccs")
  if (target %in% DBI::dbListTables(con)) return(target)
  DBI::dbWriteTable(con, target, ccs$map, temporary = TRUE)
  target
}

ccs_coverage <- function(con, ccs, codes) {
  map <- ccs_map_table(con, ccs, codes)
  DBI::dbGetQuery(con, sprintf("
    SELECT p.version, count(*)::DOUBLE AS rows, count(m.code)::DOUBLE AS mapped
    FROM %s p LEFT JOIN %s m USING (code, version)
    GROUP BY p.version ORDER BY p.version
  ", codes, map))
}

ccs_pairs <- function(con, ccs, codes) {
  sprintf("(SELECT p.note_id, m.kategorie AS kandidat
    FROM %s p JOIN %s m USING (code, version))", codes, ccs_map_table(con, ccs, codes))
}

ccs_prevalence <- function(con, ccs, codes) {
  out <- era_prevalence(con, ccs_pairs(con, ccs, codes), keys = ccs$labels$kategorie)
  out$nazev <- ccs$labels$nazev
  out$podil <- out$n / out$celkem
  ranked(out, as.integer(out$kandidat))
}

ccs_candidates <- function(prevalence) {
  prevalence$podil <- prevalence$n / prevalence$celkem
  share_candidates(ranked(prevalence, as.integer(prevalence$kandidat)))
}

ccs_table <- function(rows) {
  data.frame(
    kategorie = rows$kandidat, nazev = rows$nazev, era_share_text(rows)
  )
}
