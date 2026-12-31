args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Použití: Rscript analysis/scripts/extraction-costs-report.R <costs> <out>")
}

source("R/thesis/dua.R")
source("R/thesis/export.R")
source("R/thesis/contract.R")
source("analysis/R/provenance.R")
source("analysis/R/extraction.R")
source("analysis/R/extraction_costs.R")

invisible(write_extraction_costs_report(args[[1]], args[[2]]))
