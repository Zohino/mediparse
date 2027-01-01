args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) {
  stop("Použití: Rscript analysis/scripts/extraction-errors-report.R <errors> <out> <categories>")
}

source("R/thesis/dua.R")
source("R/thesis/export.R")
source("R/thesis/contract.R")
source("analysis/R/provenance.R")
source("analysis/R/extraction.R")
source("analysis/R/extraction_errors.R")

invisible(write_extraction_errors_report(args[[1]], args[[2]], args[[3]]))
