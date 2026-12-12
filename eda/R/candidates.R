CANDIDATE_SHARE <- 0.01

share_candidates <- function(rows) {
  rows[!is.na(rows$podil) & rows$podil >= CANDIDATE_SHARE, , drop = FALSE]
}
