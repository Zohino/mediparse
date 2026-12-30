args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4L) {
  stop("Použití: Rscript analysis/scripts/extraction-report.R <evaluation> <out> <categories> <candidates>")
}

source("R/thesis/dua.R")
source("R/thesis/export.R")
source("R/thesis/contract.R")
source("analysis/R/runs.R")
source("analysis/R/provenance.R")
source("analysis/R/extraction.R")

invisible(write_extraction_report(args[[1]], args[[2]], args[[3]], args[[4]]))
