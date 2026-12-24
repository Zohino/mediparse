args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) {
  stop("Použití: Rscript analysis/scripts/metrics-report.R <experiment> <out> <candidates>")
}

source("R/thesis/dua.R")
source("R/thesis/export.R")
source("R/thesis/contract.R")
source("analysis/R/runs.R")
source("analysis/R/pareto.R")
source("analysis/R/cost_folds.R")
source("analysis/R/provenance.R")

# Rscript nesmí automaticky vypsat ggplot na výchozí pdf() bez písma práce.
invisible(write_runs_report(args[[1]], args[[2]], args[[3]]))
invisible(write_pareto_report(args[[1]], args[[2]]))
invisible(write_cost_folds_report(args[[1]], args[[2]]))

source("analysis/R/model_map.R")
invisible(write_model_map_report(args[[1]], args[[2]], args[[3]]))
