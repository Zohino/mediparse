DISTORTING_SECTIONS <- local({
  diagnostic <- diagnostic_keys(read_section_headers(section_headers_path()))
  list(
    diagnoses = diagnostic,
    # Pokyny vyjmenovávají i varovné příznaky bez vztahu ke kódu pobytu.
    symptoms = c(diagnostic, "discharge_instructions"),
    # Seznam výkonů opisuje kódy pobytu, anamnéza zahrnuje i dřívější operace.
    procedures = c("major_procedure", "past_medical_history"),
    drugs = c("allergies", "medications_on_admission", "discharge_medications")
  )
})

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
    texts <- texts_without_sections(con, DISTORTING_SECTIONS[[kind]], paste0("texts_", kind))
    without <- mention_agreement(con, terms[[kind]], negation, coded[[kind]],
      paste0("mention_flags_", kind, "_bez"), texts = texts)
    DBI::dbExecute(con, paste("DROP TABLE", texts))
    without <- without[match(out$kandidat, without$kandidat), , drop = FALSE]
    if (!identical(out$icd, without$icd) || !identical(out$celkem, without$celkem)) {
      stop("Měření bez oddílů má jinou populaci než celá zpráva.")
    }
    counts <- c("zminka", "tvrzeni", "icd_zminka", "icd_tvrzeni")
    out[paste0(counts, "_bez_oddilu")] <- without[counts]
    out$p_icd_zminka_bez_oddilu <- out$icd_zminka_bez_oddilu / out$zminka_bez_oddilu
    out$p_zminka_icd_bez_oddilu <- out$icd_zminka_bez_oddilu / out$icd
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
      median_p_zminka_icd = stats::median(rows$p_zminka_icd, na.rm = TRUE),
      median_p_icd_zminka_bez_oddilu = stats::median(rows$p_icd_zminka_bez_oddilu, na.rm = TRUE),
      median_p_zminka_icd_bez_oddilu = stats::median(rows$p_zminka_icd_bez_oddilu, na.rm = TRUE))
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
    rows[c("stitek", "icd", "zminka", "tvrzeni", "icd_zminka", "icd_tvrzeni", "celkem",
      "zminka_bez_oddilu", "tvrzeni_bez_oddilu", "icd_zminka_bez_oddilu", "icd_tvrzeni_bez_oddilu")]))
}
