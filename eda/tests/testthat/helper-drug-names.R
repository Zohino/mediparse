use_drug_names <- function(mapping, env = parent.frame()) {
  directory <- withr::local_tempdir(.local_envir = env)
  withr::local_envvar(MEDIPARSE_EDA_CACHE = directory, .local_envir = env)
  con <- DBI::dbConnect(duckdb::duckdb())
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
  DBI::dbWriteTable(con, "mapping", data.frame(name = names(mapping), entity = unname(mapping)))
  DBI::dbExecute(con, sprintf("COPY mapping TO %s (FORMAT parquet)",
    DBI::dbQuoteString(con, file.path(directory, "drug_names.parquet"))))
  invisible(directory)
}
