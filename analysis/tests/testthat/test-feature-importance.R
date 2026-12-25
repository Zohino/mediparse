test_that("kontrakt příznaků hlídá každý sloupec, typ i zakázaný NULL", {
  expect_equal(nrow(read_feature_importance(FEATURE_IMPORTANCE_FIXTURE)), 12)
  for (field in names(FEATURE_IMPORTANCE_COLUMNS)) {
    for (change in c(sprintf("EXCLUDE (%s)", field), sprintf("REPLACE (TRUE AS %s)", field),
                     sprintf("REPLACE (NULL::%s AS %s)", FEATURE_IMPORTANCE_COLUMNS[[field]], field))) {
      path <- write_contract_parquet(sprintf("SELECT * %s FROM read_parquet('%s')", change, FEATURE_IMPORTANCE_FIXTURE))
      withr::defer(unlink(path))
      expect_error(read_feature_importance(path), field)
    }
  }
})

test_that("výklad exportuje tabulku a graf se dvěma vstupy a ručně vypočtenými buňkami", {
  dir <- withr::local_tempdir()
  feature_importance_chain(dir)
  out <- file.path(dir, "out")
  result <- withVisible(write_feature_importance_report(dir, out, CANDIDATES_FIXTURE))
  outputs <- c("feature-importance.tex", "feature-importance.pdf")
  expect_false(result$visible)
  expect_setequal(basename(result$value), c(outputs, paste0(outputs, ".meta.json")))
  expect_true(all(file.exists(result$value)))
  inputs <- file.path(dir, "en-classical", c("feature_importance.parquet", "feature_importance_manifest.json"))
  for (name in outputs) {
    sidecar <- jsonlite::fromJSON(file.path(out, paste0(name, ".meta.json")), simplifyVector = FALSE)
    expect_identical(sidecar$inputs, lapply(inputs, function(path) list(path = path, sha256 = coreutils_sha256(path))))
    expect_length(sidecar$evaluation_manifests, 1)
  }
  data <- read_feature_importance(inputs[1])
  labels <- stats::setNames(diagnosis_labels(unique(data$diagnosis), CANDIDATES_FIXTURE), unique(data$diagnosis))
  table <- feature_importance_table(data, labels)
  expect_equal(nrow(table), 10)
  expect_identical(table[["Vliv [rozsah foldů]"]][c(1, 6)], rep("0,155 [0,150; 0,160]", 2))
  expect_identical(table[["Váha [rozsah foldů]"]][c(1, 6)], rep("+0,400 [+0,300; +0,500]", 2))
  expect_identical(table[["Podíl zpráv (%)"]][c(1, 6)], rep("40,0", 2))
  expect_identical(table[["Váha [rozsah foldů]"]][c(2, 7)], rep("−0,800 [−1,00; −0,600]", 2))
  expect_identical(table[["Podíl zpráv (%)"]][c(2, 7)], rep("23,3", 2))
  expect_identical(table$Diagnóza, c(labels[[1]], rep("", 4), labels[[2]], rep("", 4)))
  expect_false("term six" %in% table$Příznak)
  figure <- feature_importance_figure(data, labels)
  expect_equal(sum(figure$data$feature == "term six"), 2)
  expect_identical(figure$data$signed_influence[1:2], c(.155, -.1))
  tex <- readLines(file.path(out, "feature-importance.tex"))
  expect_true(any(grepl("\\texttt{no \\_\\_num\\_\\_}", tex, fixed = TRUE)))
})

test_that("výklad odmítne změněný parquet i cizí evaluaci před exportem", {
  for (corruption in c("parquet", "evaluation")) {
    dir <- withr::local_tempdir()
    feature_importance_chain(dir)
    out <- file.path(dir, "out")
    if (corruption == "parquet") {
      path <- file.path(dir, "en-classical", "feature_importance.parquet")
      changed <- write_contract_parquet(sprintf("SELECT * REPLACE (influence + 0.001 AS influence) FROM read_parquet('%s')", path))
      file.copy(changed, path, overwrite = TRUE)
      withr::defer(unlink(changed))
      message <- "importance_sha256"
    } else {
      change_json(file.path(dir, "en-classical", "evaluation_manifest.json"), function(value) {
        value$metrics_sha256 <- paste(rep("0", 64), collapse = "")
        value
      })
      message <- "evaluation_manifest_sha256"
    }
    expect_error(write_feature_importance_report(dir, out, CANDIDATES_FIXTURE), message)
    expect_false(dir.exists(out))
  }
})
