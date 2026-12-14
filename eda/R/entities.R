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
    remainder <- identical(entry$sections, "remainder")
    sections <- entry$sections
    if (!remainder && (!is.list(sections) || !is.null(names(sections)) || length(sections) == 0L ||
        !all(vapply(sections, scalar_text, logical(1))) ||
        !all(unlist(sections) %in% setdiff(lexicon$sections$sekce, "other")))) invalid()
    if (!is.null(entry$reference) && (!scalar_text(entry$reference) || !remainder ||
        entry$reference != ENTITY_CLASSES[[entry$entity_class]])) invalid()
    entry$reference <- if (is.null(entry$reference)) NA_character_ else entry$reference
    entry$sections <- as.character(unlist(sections, use.names = FALSE))
    entry
  })
  for (kind in names(ENTITY_CLASSES)) {
    entries <- Filter(function(entry) entry$entity_class == kind, categories)
    remainder <- vapply(entries, function(entry) identical(entry$sections, "remainder"), logical(1))
    sections <- unlist(lapply(entries[!remainder], `[[`, "sections"), use.names = FALSE)
    if (sum(remainder) != 1L || anyDuplicated(sections)) invalid()
  }
  categories
}

ccs_labels <- function(keys, ccs) {
  paste(keys, ccs$labels$nazev[match(keys, ccs$labels$kategorie)])
}

entity_agreement <- function(con, terms, candidates, negation) {
  diagnoses <- read_ccs("diagnoses")
  procedures <- read_ccs("procedures")
  coded <- list(
    diagnoses = ccs_pairs(con, diagnoses, pool_free_codes(con, candidates)),
    symptoms = symptom_pairs(con),
    procedures = ccs_pairs(con, procedures, procedure_codes(con)),
    drugs = drug_entity_pairs(con, terms$drugs)
  )
  labels <- list(
    diagnoses = ccs_labels(names(terms$diagnoses), diagnoses),
    symptoms = paste(names(terms$symptoms), vapply(terms$symptoms, `[[`, character(1), "label_en")),
    procedures = ccs_labels(names(terms$procedures), procedures),
    drugs = names(terms$drugs)
  )
  stats::setNames(lapply(names(ENTITY_CLASSES), function(kind) {
    out <- mention_agreement(con, terms[[kind]], negation, coded[[kind]], paste0("mention_flags_", kind))
    out$stitek <- labels[[kind]]
    out$p_icd_zminka <- out$icd_zminka / out$zminka
    out$p_zminka_icd <- out$icd_zminka / out$icd
    out[order(-out$p_icd_zminka, seq_len(nrow(out)), na.last = TRUE), , drop = FALSE]
  }), names(ENTITY_CLASSES))
}

entity_summary <- function(agreement) {
  do.call(rbind, lapply(names(ENTITY_CLASSES), function(kind) {
    rows <- agreement[[kind]]
    data.frame(trida = unname(ENTITY_CLASSES[[kind]]), entit = nrow(rows),
      bez_zminky = sum(rows$zminka == 0),
      median_p_icd_zminka = stats::median(rows$p_icd_zminka, na.rm = TRUE),
      median_p_zminka_icd = stats::median(rows$p_zminka_icd, na.rm = TRUE))
  }))
}

entity_points <- function(agreement) {
  do.call(rbind, lapply(names(ENTITY_CLASSES), function(kind) {
    rows <- agreement[[kind]]
    rows <- rows[!is.na(rows$p_icd_zminka) & !is.na(rows$p_zminka_icd), , drop = FALSE]
    data.frame(trida = factor(rep(ENTITY_CLASSES[[kind]], nrow(rows)), levels = unname(ENTITY_CLASSES)),
      p_zminka_icd = rows$p_zminka_icd, p_icd_zminka = rows$p_icd_zminka)
  }))
}

entity_export <- function(agreement) {
  lapply(agreement, function(rows) data.frame(klic = rows$kandidat,
    rows[c("stitek", "icd", "zminka", "tvrzeni", "icd_zminka", "icd_tvrzeni", "celkem")]))
}
