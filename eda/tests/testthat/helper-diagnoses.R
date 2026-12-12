bulk <- function(code, version, n, tag = code) {
  hadm <- paste0(tag, "-v", version, "-", seq_len(n))
  data.frame(hadm_id = hadm, icd_code = code, icd_version = version, stringsAsFactors = FALSE)
}

notes_for <- function(codes) {
  hadm <- unique(codes$hadm_id)
  data.frame(
    note_id = paste0("n-", hadm),
    subject_id = paste0("s-", hadm),
    hadm_id = hadm,
    text = paste0(hadm, strrep("x", SHORT_LIMIT)),
    stringsAsFactors = FALSE
  )
}

diag_con <- function(codes, notes = notes_for(codes), titles = NULL, env = parent.frame()) {
  mimic_con(discharge = notes, diagnoses_icd = codes, d_icd_diagnoses = titles, env = env)
}

published_prevalence <- function(n, total = 1000) {
  keys <- names(n)
  total <- rep_len(total, length(n))
  data.frame(
    kandidat = keys, n = n, n9 = n, n10 = n, celkem = total,
    celkem9 = total, celkem10 = total, stringsAsFactors = FALSE
  )
}
