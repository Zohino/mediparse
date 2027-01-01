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
source("analysis/R/model_map.R")
source("analysis/R/feature_importance.R")
source("analysis/R/calibration.R")
source("analysis/R/classification_errors.R")

# Rscript nesmí automaticky vypsat ggplot na výchozí pdf() bez písma práce.
invisible(write_runs_report(args[[1]], args[[2]], args[[3]]))
invisible(write_pareto_report(args[[1]], args[[2]]))
invisible(write_cost_folds_report(args[[1]], args[[2]]))
invisible(write_model_map_report(args[[1]], args[[2]], args[[3]]))
invisible(write_feature_importance_report(args[[1]], args[[2]], args[[3]]))
invisible(write_calibration_report(args[[1]], args[[2]], args[[3]]))
invisible(write_classification_errors_report(args[[1]], args[[2]], args[[3]]))
invisible(write_normalization_report(args[[1]], args[[2]], args[[3]]))
