# Popisek z dat s méně zprávami může být doslovným úryvkem zprávy nebo vzácnou
# hodnotou mimo veřejný číselník (hlavičky, n-gramy, kódy ICD).
LABEL_MIN_NOTES <- 10L
UNKNOWN_LABEL <- "neuvedeno"
HIDDEN_LABEL <- paste0("jiná hodnota (méně než ", LABEL_MIN_NOTES, " zpráv)")
NBSP <- "\u00a0"

format_number <- function(x) {
  format(x, big.mark = NBSP, scientific = FALSE, trim = TRUE)
}

dua_decimal <- function(x) {
  format(round(x, 1), nsmall = 1, decimal.mark = ",", big.mark = NBSP, trim = TRUE)
}

number_text <- function(x) {
  ifelse(is.na(x), "–", format_number(x))
}

percent_text <- function(n, total) {
  total <- rep_len(total, length(n))
  out <- rep("–", length(n))
  known <- !is.na(n) & !is.na(total) & total > 0
  out[known] <- dua_decimal(100 * n[known] / total[known])
  # Nenulový počet zaokrouhlený na 0,0 by vedle čísla zpráv vypadal jako rozpor (22 zpráv, 0,0 %).
  out[known & n > 0 & out == dua_decimal(0)] <- paste0("<", NBSP, dua_decimal(0.1))
  out
}

percent_label <- function(n, total) {
  share <- percent_text(n, total)
  ifelse(share == "–", share, paste0(share, NBSP, "%"))
}

share_table <- function(df) {
  out <- df
  out$n <- number_text(df$n)
  out$podil <- percent_text(df$n, sum(df$n))
  out
}

published_categories <- function(pairs, always_public = character()) {
  pairs <- unique(pairs)
  known <- pairs[!is.na(pairs$kategorie), , drop = FALSE]
  counts <- table(known$kategorie)
  public <- names(counts)[counts >= LABEL_MIN_NOTES | names(counts) %in% always_public]
  out <- data.frame(kategorie = as.character(public), n = as.numeric(counts[public]))
  out <- out[order(-out$n, out$kategorie, method = "radix"), , drop = FALSE]
  bins <- data.frame(kategorie = c(HIDDEN_LABEL, UNKNOWN_LABEL), n = c(
    length(unique(known$note_id[!known$kategorie %in% public])),
    length(unique(pairs$note_id[is.na(pairs$kategorie)]))))
  out <- rbind(out, bins[bins$n > 0, , drop = FALSE])
  rownames(out) <- NULL
  out
}
