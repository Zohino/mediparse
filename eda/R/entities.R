is_remainder <- function(entry) identical(entry$sections, "remainder")

extraction_categories_path <- function() config_path("extraction_categories.json")

read_extraction_categories <- function(path, lexicon) {
  invalid <- function() stop("Neplatný config extraction_categories.json: ", path, call. = FALSE)
  raw <- tryCatch(jsonlite::read_json(path), error = function(error) invalid())
  if (!object_keys(raw, "categories")) invalid()
  categories <- raw$categories
  if (!is.list(categories) || length(categories) == 0L || is.null(names(categories)) ||
      any(!nzchar(names(categories))) || anyDuplicated(names(categories))) invalid()
  categories <- lapply(categories, function(entry) {
    if (!object_keys(entry, c("label_cs", "entity_class", "reference", "sections")) ||
        !scalar_text(entry$label_cs) || !scalar_text(entry$entity_class) ||
        !entry$entity_class %in% names(ENTITY_CLASSES)) invalid()
    remainder <- is_remainder(entry)
    sections <- entry$sections
    if (!remainder && (!is.list(sections) || !is.null(names(sections)) || length(sections) == 0L ||
        !all(vapply(sections, scalar_text, logical(1))) ||
        !all(unlist(sections) %in% setdiff(lexicon$sections$sekce, OTHER_SECTION)))) invalid()
    # category_texts vyřezává všechny přidělené oddíly třídy; kategorie se seznamem
    # by se bez této stráže ověřovala nad textem bez vlastních oddílů.
    if (!is.null(entry$reference) && (!scalar_text(entry$reference) || !remainder ||
        entry$reference != ENTITY_CLASSES[[entry$entity_class]])) invalid()
    entry$reference <- if (is.null(entry$reference)) NA_character_ else entry$reference
    entry$sections <- as.character(unlist(sections, use.names = FALSE))
    entry
  })
  for (kind in names(ENTITY_CLASSES)) {
    remainders <- Filter(function(entry) entry$entity_class == kind && is_remainder(entry), categories)
    if (length(remainders) != 1L || anyDuplicated(assigned_sections(categories, kind))) invalid()
  }
  categories
}

ccs_labels <- function(keys, ccs) {
  paste(keys, ccs$labels$nazev[match(keys, ccs$labels$kategorie)])
}

assigned_sections <- function(categories, kind) {
  entries <- Filter(function(entry) entry$entity_class == kind &&
    !is_remainder(entry), categories)
  unlist(lapply(entries, `[[`, "sections"), use.names = FALSE)
}

category_texts <- function(con, categories, key) {
  kind <- categories[[key]]$entity_class
  sections <- assigned_sections(categories, kind)
  if (length(sections) == 0L) return("discharge")
  texts_without_sections(con, sections, paste0("category_texts_", kind))
}

entity_agreement <- function(con, terms, candidates, negation, categories) {
  diagnoses <- read_ccs("diagnoses")
  procedures <- read_ccs("procedures")
  coded <- list(
    diagnoses = ccs_pairs(con, diagnoses, codes_without_prefixes(con, c(candidates, terms$health_factors))),
    symptoms = symptom_pairs(con),
    procedures = ccs_pairs(con, procedures, procedure_codes(con)),
    health_factors = candidate_notes(con, terms$health_factors),
    drugs = drug_entity_pairs(con, terms$drugs)
  )
  labels <- list(
    diagnoses = ccs_labels(names(terms$diagnoses), diagnoses),
    symptoms = paste(names(terms$symptoms), vapply(terms$symptoms, `[[`, character(1), "label_en")),
    procedures = ccs_labels(names(terms$procedures), procedures),
    health_factors = vapply(terms$health_factors, `[[`, character(1), "label_cs"),
    drugs = names(terms$drugs)
  )
  keys <- names(Filter(function(entry) !is.na(entry$reference), categories))
  stats::setNames(lapply(keys, function(key) {
    kind <- categories[[key]]$entity_class
    texts <- category_texts(con, categories, key)
    out <- mention_agreement(con, terms[[kind]], negation, coded[[kind]], paste0("mention_flags_", key), texts)
    if (texts != "discharge") DBI::dbExecute(con, paste("DROP TABLE", texts))
    out$stitek <- labels[[kind]]
    out$p_icd_zminka <- out$icd_zminka / out$zminka
    out$p_zminka_icd <- out$icd_zminka / out$icd
    out[order(-out$p_icd_zminka, seq_len(nrow(out)), na.last = TRUE), , drop = FALSE]
  }), keys)
}

entity_summary <- function(agreement, categories) {
  do.call(rbind, lapply(names(agreement), function(key) {
    rows <- agreement[[key]]
    data.frame(kategorie = categories[[key]]$label_cs, entit = nrow(rows),
      bez_zminky = sum(rows$zminka == 0),
      median_p_icd_zminka = stats::median(rows$p_icd_zminka, na.rm = TRUE),
      median_p_zminka_icd = stats::median(rows$p_zminka_icd, na.rm = TRUE))
  }))
}

entity_points <- function(agreement, categories) {
  do.call(rbind, lapply(names(agreement), function(key) {
    rows <- agreement[[key]]
    rows <- rows[!is.na(rows$p_icd_zminka) & !is.na(rows$p_zminka_icd), , drop = FALSE]
    data.frame(kategorie = factor(rep(categories[[key]]$label_cs, nrow(rows)),
      levels = vapply(categories[names(agreement)], `[[`, character(1), "label_cs")),
      p_zminka_icd = rows$p_zminka_icd, p_icd_zminka = rows$p_icd_zminka)
  }))
}

entity_export <- function(agreement) {
  lapply(agreement, function(rows) data.frame(klic = rows$kandidat,
    rows[c("stitek", "icd", "zminka", "tvrzeni", "icd_zminka", "icd_tvrzeni", "celkem")]))
}
