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

ranked <- function(rows, key_order) {
  rows[order(-rows$n, key_order(rows$kandidat), method = "radix"), , drop = FALSE]
}
