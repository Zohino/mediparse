CANDIDATE_SHARE <- 0.01

share_candidates <- function(rows) {
  rows[!is.na(rows$podil) & rows$podil >= CANDIDATE_SHARE, , drop = FALSE]
}

per_note_text <- function(x, empty) {
  if (!length(x)) return(empty)
  paste0("Medián je ", format_number(stats::median(x)), ", 90. percentil ",
    format_number(stats::quantile(x, 0.9)), " a maximum ", format_number(max(x)), ".")
}

per_note_figure <- function(per_note, column, xlab) {
  ggplot2::ggplot(per_note, ggplot2::aes(.data[[column]])) +
    ggplot2::geom_histogram(binwidth = 1, boundary = 0.5) +
    ggplot2::labs(x = xlab, y = "Zprávy") + theme_thesis()
}

era_gap_text <- function(gaps, labels, explanation) {
  ratio <- number_phrase(ERA_RATIO)
  switch(gaps$kind,
    rozdily = if (nrow(gaps$gaps) == 0L) {
      paste0("Žádný kandidát nemá prevalenci v jedné éře víc než ", ratio,
        "krát větší než v druhé.")
    } else {
      paste0("Poměr prevalencí větší než ", ratio, " mají kandidáti: ", join_labels(labels),
        ". Rozdíl může odrážet ", explanation, ".")
    },
    nelze = "Rozdíly nelze posoudit: chybí kandidáti nebo zprávy jedné éry."
  )
}

ranked <- function(rows, keys) {
  rows[order(-rows$n, keys, method = "radix"), , drop = FALSE]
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

era_candidate_table <- function(rows) {
  data.frame(
    kategorie = rows$kandidat, nazev = rows$nazev, era_share_text(rows)
  )
}
