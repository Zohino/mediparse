args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Použití: Rscript analysis/scripts/unlinked-expressions-report.R <expressions> <out>")
}

source("R/thesis/dua.R")
source("R/thesis/export.R")
source("R/thesis/contract.R")
source("analysis/R/provenance.R")
source("analysis/R/extraction.R")
source("analysis/R/unlinked_expressions.R")

invisible(write_unlinked_expressions_report(args[[1]], args[[2]]))
