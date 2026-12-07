test_that("tabulka běhů čte sdílený kontrakt s metrikami a provenancí", {
  runs <- read_runs(RUNS_FIXTURE)
  expect_identical(names(runs), names(RUNS_COLUMNS))
  expect_identical(runs$row_id, rep(c("en-classical", "en-classical-strip"), each = 2))
  expect_identical(runs$diagnosis, rep(c("diabetes", "copd"), 2))
  expect_equal(runs$test_notes, rep(40, 4))
  expect_equal(runs$test_positives, c(12, 10, 12, 10))
  expect_identical(runs$roc_auc_mean, c(0.8, 0.7, 0.85, 0.9))
  expect_identical(runs$roc_auc_sd, c(0.283, 0.1, 0.15, 0.05))
  expect_identical(runs$pr_auc_mean, c(0.9, 0.55, 0.75, 0.8))
  expect_identical(runs$pr_auc_sd, c(0.141, 0.2, 0.12, 0.1))
  expect_identical(runs$evaluation_dirty, c(FALSE, FALSE, TRUE, TRUE))
})

test_that("read_runs odmítne cizí typ sloupce", {
  path <- write_contract_parquet(sprintf(
    "SELECT * REPLACE (1::INTEGER AS roc_auc_sd) FROM read_parquet('%s')", RUNS_FIXTURE
  ))
  withr::defer(unlink(path))
  expect_error(read_runs(path), "roc_auc_sd.*DOUBLE.*INTEGER")
})
