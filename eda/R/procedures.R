CANDIDATE_SHARE <- 0.01

ccs_paths <- function() {
  list(
    icd9 = project_path("resources", "icd", "Single_Level_CCS_2015.zip"),
    icd10 = project_path("resources", "icd", "ccs_pr_icd10pcs_2020_1.zip")
  )
}

read_ccs <- function(paths = ccs_paths()) {
  read_member <- function(path, member, skip = 0L) {
    utils::read.csv(unz(path, member), skip = skip, colClasses = "character", check.names = FALSE)
  }
  clean <- function(x) trimws(gsub("'", "", x, fixed = TRUE))
  nine <- read_member(paths$icd9, "$prref 2015.csv", skip = 1L)
  ten <- read_member(paths$icd10, "ccs_pr_icd10pcs_2020_1.csv")
  map_rows <- function(rows, version) {
    data.frame(code = clean(rows[[1]]), version = version, kategorie = clean(rows[[2]]))
  }
  map <- rbind(map_rows(nine, 9L), map_rows(ten, 10L))
  labels <- read_member(paths$icd9, "prlabel 2014.csv")
  labels <- data.frame(kategorie = clean(labels[[1]]), nazev = trimws(labels[[2]]))
  map <- map[nzchar(map$code), ]
  labels <- labels[grepl("^[0-9]+$", labels$kategorie), ]
  list(map = map, labels = labels,
    pcs_missing = setdiff(labels$kategorie, map$kategorie[map$version == 10L]))
}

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

ccs_map_table <- function(con, ccs) {
  target <- "ccs_map"
  if (target %in% DBI::dbListTables(con)) return(target)
  DBI::dbWriteTable(con, target, ccs$map, temporary = TRUE)
  target
}

ccs_coverage <- function(con, ccs) {
  codes <- procedure_codes(con)
  map <- ccs_map_table(con, ccs)
  DBI::dbGetQuery(con, sprintf("
    SELECT p.version, count(*)::DOUBLE AS rows, count(m.code)::DOUBLE AS mapped
    FROM %s p LEFT JOIN %s m USING (code, version)
    GROUP BY p.version ORDER BY p.version
  ", codes, map))
}

ccs_prevalence <- function(con, ccs) {
  codes <- procedure_codes(con)
  eras <- note_eras(con, diagnosis_codes(con))
  era <- era_summary(con)
  map <- ccs_map_table(con, ccs)
  found <- DBI::dbGetQuery(con, sprintf("
    SELECT m.kategorie,
      count(DISTINCT p.note_id)::DOUBLE AS n,
      count(DISTINCT p.note_id) FILTER (WHERE e.v9)::DOUBLE AS n9,
      count(DISTINCT p.note_id) FILTER (WHERE e.v10)::DOUBLE AS n10
    FROM %s p JOIN %s m USING (code, version)
    LEFT JOIN %s e USING (note_id)
    GROUP BY m.kategorie
  ", codes, map, eras))
  out <- merge(ccs$labels, found, by = "kategorie", all.x = TRUE, sort = FALSE)
  names(out)[names(out) == "kategorie"] <- "kandidat"
  for (column in c("n", "n9", "n10")) out[[column]][is.na(out[[column]])] <- 0
  out$celkem <- era$notes
  out$celkem9 <- era$n9
  out$celkem10 <- era$n10
  ccs_ordered(out)
}

ccs_ordered <- function(rows) {
  rows$podil <- ifelse(rows$celkem > 0, rows$n / rows$celkem, NA_real_)
  rows[order(-rows$n, as.integer(rows$kandidat)), , drop = FALSE]
}

ccs_candidates <- function(prevalence) {
  rows <- if ("podil" %in% names(prevalence)) prevalence else ccs_ordered(prevalence)
  rows[!is.na(rows$podil) & rows$podil >= CANDIDATE_SHARE, , drop = FALSE]
}

ccs_table <- function(rows) {
  data.frame(
    kategorie = rows$kandidat, nazev = rows$nazev, n = number_text(rows$n),
    podil = percent_text(rows$n, rows$celkem),
    icd9 = percent_text(rows$n9, rows$celkem9),
    icd10 = percent_text(rows$n10, rows$celkem10)
  )
}
