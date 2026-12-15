ENTITY_CLASSES <- c(diagnoses = "diagnoses_icd", symptoms = "diagnoses_icd", procedures = "procedures_icd", health_factors = "diagnoses_icd", drugs = "prescriptions")

text_mentions_path <- function() config_path("text_mentions.json")

extraction_terms_path <- function() config_path("extraction_terms.json")

extraction_entry <- function(entry, kind, invalid) {
  arrays <- c("keywords_en", "acronyms_en", if (kind == "drugs") "names",
    if (kind == "health_factors") c("icd9_prefixes", "icd10_prefixes"))
  fields <- c(arrays, if (kind == "symptoms") "label_en", if (kind == "health_factors") "label_cs")
  valid <- object_keys(entry, fields) && all(vapply(arrays, function(field) {
    value <- entry[[field]]
    is.list(value) && is.null(names(value)) &&
      (field == "acronyms_en" || length(value) > 0L) &&
      all(vapply(value, scalar_text, logical(1)))
  }, logical(1)))
  if (kind == "symptoms") valid <- valid && scalar_text(entry$label_en)
  if (kind == "health_factors") valid <- valid && scalar_text(entry$label_cs)
  if (kind == "drugs") valid <- valid && !anyDuplicated(entry$names)
  if (!valid) invalid()
  entry[arrays] <- lapply(entry[arrays], function(value) as.character(unlist(value, use.names = FALSE)))
  entry
}

read_extraction_terms <- function(path) {
  invalid <- function() stop("Neplatný config extraction_terms.json: ", path, call. = FALSE)
  raw <- tryCatch(jsonlite::read_json(path), error = function(error) invalid())
  kinds <- names(ENTITY_CLASSES)
  if (!object_keys(raw, kinds)) invalid()
  out <- lapply(kinds, function(kind) {
    entries <- raw[[kind]]
    if (!is.list(entries) || is.null(names(entries)) ||
        any(!nzchar(names(entries))) || anyDuplicated(names(entries))) invalid()
    lapply(entries, extraction_entry, kind = kind, invalid = invalid)
  })
  stats::setNames(out, kinds)
}

read_text_mentions <- function(path) {
  invalid <- function() stop("Neplatný config text_mentions.json: ", path, call. = FALSE)
  raw <- tryCatch(jsonlite::read_json(path), error = function(error) invalid())
  valid <- object_keys(raw, "negation") &&
    object_keys(raw$negation, c("cues", "window_chars")) &&
    is.integer(raw$negation$window_chars) && length(raw$negation$window_chars) == 1L &&
    raw$negation$window_chars >= 0L && all(vapply(raw$negation$cues, scalar_text, logical(1)))
  if (!valid) invalid()
  list(negation = list(
    cues = as.character(unlist(raw$negation$cues)),
    window_chars = as.integer(raw$negation$window_chars)
  ))
}

MENTION_FLOOR <- 0.5
SELECTION_SIZE <- 5L
# Paměť dotazu roste s počtem výrazů × délkou textu × počtem vláken.
MENTION_BATCH <- 10L

phrase_escape <- function(x) {
  gsub(" ", "\\s+", re2_escape(x), fixed = TRUE)
}

re2_escape <- function(x) {
  gsub("([.+*?(){}|^$\\\\\\[\\]])", "\\\\\\1", x, perl = TRUE)
}

mention_pattern <- function(keywords, acronyms) {
  alternatives <- c(
    if (length(keywords) > 0L) sprintf("(?i:%s)", paste(phrase_escape(keywords), collapse = "|")),
    re2_escape(acronyms)
  )
  if (length(alternatives) == 0L) {
    stop("Zmínka potřebuje aspoň jedno klíčové slovo nebo zkratku.")
  }
  sprintf("\\b(?:%s)\\b", paste(alternatives, collapse = "|"))
}

negated_pattern <- function(cues, window, mention) {
  sprintf(
    "(?i:\\b(?:%s)\\b)[^.;\\n]{0,%d}%s",
    paste(phrase_escape(cues), collapse = "|"), as.integer(window), mention
  )
}

mention_terms <- function(entities, negation) {
  lapply(seq_along(entities), function(index) {
    entry <- entities[[index]]
    mention <- mention_pattern(entry$keywords_en, entry$acronyms_en)
    list(column = sprintf("e%03d", index), mention = mention,
      negated = negated_pattern(negation$cues, negation$window_chars, mention))
  })
}

mention_flags_batch <- function(con, terms, table, texts = "discharge") {
  quote <- function(x) DBI::dbQuoteString(con, x)
  found <- vapply(terms, function(term) {
    sprintf("coalesce(regexp_matches(d.text, %s), false) AS %s_m", quote(term$mention), term$column)
  }, character(1))
  asserted <- vapply(terms, function(term) {
    sprintf(
      "CASE WHEN %s_m THEN regexp_matches(regexp_replace(text, %s, '', 'g'), %s) ELSE false END AS %s_t",
      term$column, quote(term$negated), quote(term$mention), term$column
    )
  }, character(1))
  DBI::dbExecute(con, sprintf("
    CREATE OR REPLACE TEMP TABLE %s AS
    WITH corpus AS (%s),
    found AS (
      SELECT c.note_id, d.text, %s
      FROM corpus c JOIN %s d ON d.note_id = c.note_id
    )
    SELECT note_id, %s, %s FROM found
  ", table, input_corpus_sql(con), paste(found, collapse = ", "), texts,
    paste(sprintf("%s_m", vapply(terms, `[[`, character(1), "column")), collapse = ", "),
    paste(asserted, collapse = ", ")))
}

mention_flags <- function(con, entities, negation, table, texts = "discharge") {
  terms <- mention_terms(entities, negation)
  batches <- split(terms, ceiling(seq_along(terms) / MENTION_BATCH))
  tables <- paste0(table, "_b", seq_along(batches))
  for (index in seq_along(batches)) {
    mention_flags_batch(con, batches[[index]], tables[[index]], texts)
  }
  columns <- vapply(terms, `[[`, character(1), "column")
  joined <- paste(c(tables[1], sprintf("JOIN %s USING (note_id)", tables[-1])), collapse = " ")
  DBI::dbExecute(con, sprintf(
    "CREATE OR REPLACE TEMP TABLE %s AS SELECT note_id, %s FROM %s", table,
    paste(c(paste0(columns, "_m"), paste0(columns, "_t")), collapse = ", "), joined
  ))
  for (batch_table in tables) DBI::dbExecute(con, paste("DROP TABLE", batch_table))
  table
}

count_flags <- function(column, within = NULL) {
  scope <- if (is.null(within)) "" else sprintf(" AND %s", within)
  list(
    zminka = sprintf("count(*) FILTER (WHERE %s_m%s)", column, scope),
    tvrzeni = sprintf("count(*) FILTER (WHERE %s_t%s)", column, scope)
  )
}

mention_agreement <- function(con, entities, negation, coded, table, texts = "discharge") {
  flags <- mention_flags(con, entities, negation, table, texts)
  notes <- paste0(table, "_coded")
  DBI::dbExecute(con, sprintf(
    "CREATE OR REPLACE TEMP TABLE %s AS SELECT DISTINCT note_id, kandidat FROM %s", notes, coded
  ))
  terms <- mention_terms(entities, negation)
  selects <- vapply(seq_along(entities), function(index) {
    key <- DBI::dbQuoteString(con, names(entities)[[index]])
    column <- terms[[index]]$column
    within <- "c.note_id IS NOT NULL"
    all <- count_flags(column)
    coded_counts <- count_flags(column, within)
    sprintf("
      SELECT %s AS kandidat, count(*) FILTER (WHERE %s) AS icd,
        %s AS zminka, %s AS tvrzeni, %s AS icd_zminka, %s AS icd_tvrzeni,
        count(*) AS celkem
      FROM %s f LEFT JOIN (SELECT note_id FROM %s WHERE kandidat = %s) c USING (note_id)
    ", key, within, all$zminka, all$tvrzeni, coded_counts$zminka, coded_counts$tvrzeni, flags, notes, key)
  }, character(1))
  # Samostatné dotazy uvolní hash tabulky kódů před další entitou.
  out <- do.call(rbind, lapply(selects, function(sql) DBI::dbGetQuery(con, sql)))
  out[names(out) != "kandidat"] <- lapply(out[names(out) != "kandidat"], as.numeric)
  out[match(names(entities), out$kandidat), , drop = FALSE]
}

agreement_verdict <- function(share) {
  ifelse(
    is.na(share), "nelze",
    ifelse(share >= MENTION_FLOOR, "splňuje", "nesplňuje")
  )
}

rubric_result <- function(band, agreement) {
  failed <- band %in% c("pod", "nad") | agreement == "nesplňuje"
  unknown <- band == "nelze" | agreement == "nelze"
  ifelse(unknown, "nelze", ifelse(failed, "neprošel", "prošel"))
}

rubric <- function(prevalence, agreement, candidates) {
  keys <- names(candidates)
  at_prevalence <- match(keys, prevalence$kandidat)
  at_agreement <- match(keys, agreement$kandidat)
  n <- as.numeric(prevalence$n[at_prevalence])
  total <- as.numeric(prevalence$celkem[at_prevalence])
  share <- agreement$icd_zminka[at_agreement] / agreement$icd[at_agreement]
  share[!is.finite(share)] <- NA_real_
  band <- band_verdict(n / total)
  verdict <- agreement_verdict(share)
  data.frame(
    kandidat = keys,
    kapitola = vapply(candidates, function(entry) entry$kapitola, character(1)),
    podil = n / total,
    pasmo = band,
    shoda = share,
    verdikt_shody = verdict,
    vysledek = rubric_result(band, verdict),
    stringsAsFactors = FALSE,
    row.names = NULL
  )
}

chapter_winners <- function(passed) {
  chapters <- unique(passed$kapitola)
  vapply(chapters, function(chapter) {
    inside <- passed[passed$kapitola == chapter, , drop = FALSE]
    inside$kandidat[which.max(inside$shoda)]
  }, character(1), USE.NAMES = FALSE)
}

select_five <- function(rubric) {
  keys <- function(result) rubric$kandidat[rubric$vysledek == result]
  if (nrow(rubric) == 0L || all(rubric$vysledek == "nelze")) {
    return(list(kind = "nelze"))
  }
  passed <- rubric[rubric$vysledek == "prošel", , drop = FALSE]
  winners <- chapter_winners(passed)
  if (length(winners) > SELECTION_SIZE) {
    stop("Pool má víc kapitol ICD-10, než kolik míst má pětice.")
  }
  rest <- passed[!passed$kandidat %in% winners, , drop = FALSE]
  rest <- rest[order(-rest$shoda, match(rest$kandidat, rubric$kandidat)), , drop = FALSE]
  filled <- utils::head(rest$kandidat, max(0L, SELECTION_SIZE - length(winners)))
  list(
    kind = "vyber",
    selected = rubric$kandidat[rubric$kandidat %in% c(winners, filled)],
    filled = rubric$kandidat[rubric$kandidat %in% filled],
    passed = keys("prošel"),
    failed = keys("neprošel"),
    unknown = keys("nelze")
  )
}

rubric_outcome <- function(rubric, selection) {
  outcome <- unname(c(
    "prošel" = "prošel", "neprošel" = "neprošel", "nelze" = "nelze posoudit"
  )[rubric$vysledek])
  outcome[rubric$kandidat %in% selection$selected] <- "vybrán"
  outcome[rubric$kandidat %in% selection$filled] <- "vybrán doplněním"
  outcome
}

rubric_table <- function(rubric, selection, candidates) {
  outcome <- if (selection$kind == "vyber") {
    rubric_outcome(rubric, selection)
  } else {
    rep("nelze posoudit", nrow(rubric))
  }
  data.frame(
    kandidat = candidate_labels(rubric$kandidat, candidates),
    kapitola = rubric$kapitola,
    pasmo = unname(BAND_LABELS[rubric$pasmo]),
    shoda = percent_text(rubric$shoda, 1),
    vysledek = outcome,
    stringsAsFactors = FALSE,
    row.names = NULL
  )
}

agreement_table <- function(agreement, labels) {
  data.frame(
    kandidat = labels,
    icd = number_text(agreement$icd),
    zminka = number_text(agreement$zminka),
    icd_zminka = number_text(agreement$icd_zminka),
    p_icd_zminka = percent_text(agreement$icd_zminka, agreement$zminka),
    p_zminka_icd = percent_text(agreement$icd_zminka, agreement$icd),
    p_tvrzeni_icd = percent_text(agreement$icd_tvrzeni, agreement$icd),
    p_icd_tvrzeni = percent_text(agreement$icd_tvrzeni, agreement$tvrzeni),
    stringsAsFactors = FALSE,
    row.names = NULL
  )
}

agreement_points <- function(agreement, candidates) {
  agreement <- agreement[agreement$icd > 0, , drop = FALSE]
  labels <- candidate_labels(names(candidates), candidates)
  metrics <- c(zminka = "P(zmínka | ICD+)", tvrzeni = "P(tvrzení | ICD+)")
  data.frame(
    kandidat = factor(
      rep(candidate_labels(agreement$kandidat, candidates), 2L),
      levels = rev(labels)
    ),
    metrika = factor(rep(unname(metrics), each = nrow(agreement)), levels = unname(metrics)),
    podil = c(agreement$icd_zminka / agreement$icd, agreement$icd_tvrzeni / agreement$icd),
    stringsAsFactors = FALSE
  )
}

labelled_keys <- function(keys, candidates) {
  join_labels(sprintf("%s (`%s`)", candidate_labels(keys, candidates), keys))
}

selection_text <- function(selection, candidates) {
  if (selection$kind == "nelze") {
    return(paste(
      "Výběr pětice nelze posoudit: u žádného kandidáta není rubrika definovaná."
    ))
  }
  if (length(selection$selected) == 0L) {
    return("Žádný kandidát rubriku nesplnil, pětici nelze vybrat a rozhodne následující úloha.")
  }
  parts <- sprintf(
    "Rubrika vybrala %s: %s.",
    count_phrase(length(selection$selected), c("diagnózu", "diagnózy", "diagnóz")),
    labelled_keys(selection$selected, candidates)
  )
  if (length(selection$filled) > 0L) {
    parts <- c(parts, sprintf(
      "Doplněním prázdných kapitol vznikla část výběru: %s.", labelled_keys(selection$filled, candidates)
    ))
  }
  if (length(selection$selected) < SELECTION_SIZE) {
    parts <- c(parts, "Pětice není úplná, o zbytku rozhodne následující úloha.")
  }
  paste(parts, collapse = " ")
}

mention_floor_text <- function() {
  paste0(round(100 * MENTION_FLOOR), NBSP, "%")
}

noise_text <- function(agreement, candidates) {
  share <- agreement$icd_zminka / agreement$zminka
  known <- !is.na(share)
  if (!any(known)) {
    return("Riziko šumu v negativní třídě nelze posoudit: žádný kandidát nemá zprávu se zmínkou.")
  }
  low <- agreement$kandidat[known & share < MENTION_FLOOR]
  if (length(low) == 0L) {
    return(sprintf(
      "Žádný kandidát nemá P(ICD+ | zmínka) pod %s, riziko šumu v negativní třídě je tedy nízké.",
      mention_floor_text()
    ))
  }
  sprintf(
    "Riziko šumu v negativní třídě se týká %s s P(ICD+ | zmínka) pod %s: %s. %s",
    count_phrase(length(low), c("kandidáta", "kandidátů", "kandidátů")), mention_floor_text(),
    join_labels(candidate_labels(low, candidates)),
    "U diagnóz s nízkou hodnotou nemusí být zpráva bez kódu, ale se zmínkou, opravdu negativní."
  )
}

EXPORT_DIGITS <- 4L

share_or_na <- function(numerator, denominator) {
  value <- round(numerator / denominator, EXPORT_DIGITS)
  ifelse(is.finite(value), value, NA_real_)
}

synthetic_parameters <- function(selection, prevalence, agreement, cells, candidates) {
  keys <- if (selection$kind == "vyber") names(candidates)[names(candidates) %in% selection$selected] else character()
  named <- function(values) {
    if (length(keys) == 0L) {
      return(structure(list(), names = character()))
    }
    stats::setNames(as.list(values), keys)
  }
  at_prevalence <- match(keys, prevalence$kandidat)
  at_agreement <- match(keys, agreement$kandidat)
  conditional <- lapply(keys, function(row) {
    inside <- cells[cells$radek == row, , drop = FALSE]
    shares <- vapply(keys, function(column) {
      if (column == row) return(1)
      at <- inside$sloupec == column
      if (sum(at) == 1L) share_or_na(inside$n_ij[at], inside$n_i[at]) else NA_real_
    }, numeric(1))
    stats::setNames(as.list(unname(shares)), keys)
  })
  mentions <- lapply(seq_along(keys), function(index) {
    row <- agreement[at_agreement[[index]], ]
    entry <- candidates[[keys[[index]]]]
    list(
      given_positive = share_or_na(row$icd_zminka, row$icd),
      given_negative = share_or_na(row$zminka - row$icd_zminka, row$celkem - row$icd),
      keywords = I(c(entry$keywords_en, entry$acronyms_en))
    )
  })
  list(
    selection = I(keys),
    prevalence = named(share_or_na(prevalence$n[at_prevalence], prevalence$celkem[at_prevalence])),
    conditional = named(conditional),
    mentions = named(mentions)
  )
}
