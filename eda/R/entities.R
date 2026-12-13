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
  lapply(agreement, function(rows) {
    lapply(seq_len(nrow(rows)), function(index) {
      row <- rows[index, ]
      c(list(klic = row$kandidat, stitek = row$stitek),
        as.list(row[c("icd", "zminka", "tvrzeni", "icd_zminka", "icd_tvrzeni", "celkem")]))
    })
  })
}
