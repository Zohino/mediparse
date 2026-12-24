test_that("report sází všechny řádky s českými čísly a AUC jako průměr ± SD", {
  dir <- withr::local_tempdir()
  runs_chain(dir)
  out <- file.path(dir, "výstupy")
  result <- withVisible(write_runs_report(dir, out, CANDIDATES_FIXTURE))
  expect_false(result$visible)
  expect_setequal(basename(result$value), c("runs.tex", "runs.pdf", "runs.tex.meta.json", "runs.pdf.meta.json"))
  expect_identical(readLines(file.path(out, "runs.tex"), encoding = "UTF-8"), c(
    "\\begin{tabular}{llrrrrrrrr}",
    "\\toprule",
    "Řádek & Diagnóza & Zprávy & Pozitivní & Přesnost & Úplnost & F1 & Správnost & ROC AUC & PR AUC\\\\",
    "\\midrule",
    "en-classical & Diabetes mellitus & 40 & 12 & 0,500 & 0,250 & 0,750 & 0,875 & 0,800 ± 0,283 & 0,900 ± 0,141\\\\",
    "en-classical & CHOPN & 40 & 10 & 0,600 & 0,300 & 0,400 & 0,850 & 0,700 ± 0,100 & 0,550 ± 0,200\\\\",
    "en-classical-strip & Diabetes mellitus & 40 & 12 & 0,700 & 0,600 & 0,650 & 0,800 & 0,850 ± 0,150 & 0,750 ± 0,120\\\\",
    "en-classical-strip & CHOPN & 40 & 10 & 0,800 & 0,500 & 0,600 & 0,900 & 0,900 ± 0,050 & 0,800 ± 0,100\\\\",
    "\\bottomrule",
    "\\end{tabular}"
  ))
  for (name in c("runs.tex", "runs.pdf")) {
    sidecar <- jsonlite::fromJSON(file.path(out, paste0(name, ".meta.json")), simplifyVector = FALSE)
    expect_identical(sidecar$inputs[[1]], list(path = file.path(dir, "runs.parquet"),
                                        sha256 = coreutils_sha256(file.path(dir, "runs.parquet"))))
    expected_paths <- file.path(dir, c("en-classical", "en-classical-strip"), "evaluation_manifest.json")
    expect_identical(sidecar$evaluation_manifests, lapply(expected_paths, function(path) {
      list(path = path, sha256 = coreutils_sha256(path))
    }))
  }
})

test_that("graf obsahuje F1 a průměry AUC každého řádku", {
  runs <- read_runs(RUNS_FIXTURE)
  plot <- runs_figure(runs, diagnosis_labels(runs$diagnosis, CANDIDATES_FIXTURE))
  expect_identical(plot$data$hodnota, c(0.75, 0.8, 0.9, 0.4, 0.7, 0.55, 0.65, 0.85, 0.75, 0.6, 0.9, 0.8))
  expect_identical(as.character(plot$data$radek), rep(c("en-classical", "en-classical-strip"), each = 6))
  expect_identical(levels(plot$data$metrika), c("F1", "ROC AUC", "PR AUC"))
  expect_identical(levels(plot$data$diagnoza), c("CHOPN", "Diabetes mellitus"))
})

test_that("PDF má šířku sazby, výšku podle řádků a Libertinus Serif", {
  dir <- withr::local_tempdir()
  runs_chain(dir)
  write_runs_report(dir, dir, CANDIDATES_FIXTURE)
  path <- file.path(dir, "runs.pdf")
  info <- system2("pdfinfo", shQuote(path), stdout = TRUE)
  box <- grep("Page size", info, value = TRUE)
  size <- as.numeric(strsplit(trimws(sub("Page size:", "", box)), " +")[[1]][c(1, 3)])
  expect_equal(size, c(16.5, 6) / 2.54 * 72, tolerance = 1 / 467.7)
  expect_true(any(grepl("LibertinusSerif", system2("pdffonts", shQuote(path), stdout = TRUE))))
})

test_that("každý otisk evaluace, metrik a druhého foldu se kontroluje", {
  for (kind in c("evaluation", "metrics", "training")) {
    dir <- withr::local_tempdir()
    runs_chain(dir)
    relative <- switch(kind, evaluation = "evaluation_manifest.json", metrics = "metrics.parquet",
                       training = "fold-1/run_manifest.json")
    path <- file.path(dir, "en-classical", relative)
    cat(" ", file = path, append = TRUE)
    expected <- switch(kind, evaluation = "evaluation_manifest_sha256", metrics = "metrics_sha256",
                       training = "training_manifest_sha256")
    expect_error(ensure_runs_lineage(chain_runs(dir), dir), expected)
  }
})

test_that("každé společné pole evaluace se porovná s tabulkou", {
  for (field in c("row_id", "metrics_sha256", "dataset_sha256", "split_sha256")) {
    dir <- withr::local_tempdir()
    runs_chain(dir)
    path <- file.path(dir, "en-classical", "evaluation_manifest.json")
    change_json(path, function(value) { value[[field]] <- "other"; value })
    refresh_runs(dir)
    expect_error(ensure_runs_lineage(chain_runs(dir), dir), field)
  }
})

test_that("kontrola projde i druhou diagnózu stejného řádku tabulky", {
  dir <- withr::local_tempdir()
  runs_chain(dir)
  for (field in c("evaluation_manifest_sha256", "metrics_sha256", "dataset_sha256", "split_sha256")) {
    runs <- chain_runs(dir)
    runs[[field]][2] <- "other"
    expect_error(ensure_runs_lineage(runs, dir), field)
  }
})

test_that("různé kohorty nebo splity tabulky se odmítnou", {
  dir <- withr::local_tempdir()
  runs_chain(dir)
  for (field in c("dataset_sha256", "split_sha256")) {
    runs <- chain_runs(dir)
    runs[[field]][3:4] <- "other"
    expect_error(ensure_runs_lineage(runs, dir), paste0("právě jeden ", field))
  }
})

test_that("všechna společná pole druhého tréninku se kontrolují i při platném otisku", {
  for (field in c("fold", "row_id", "predictions_sha256", "dataset_sha256", "split_sha256")) {
    dir <- withr::local_tempdir()
    runs_chain(dir)
    training <- file.path(dir, "en-classical", "fold-1", "run_manifest.json")
    evaluation <- file.path(dir, "en-classical", "evaluation_manifest.json")
    change_json(training, function(value) { value[[field]] <- if (field == "fold") 0L else "other"; value })
    change_json(evaluation, function(value) {
      value$folds[[2]]$training_manifest_sha256 <- coreutils_sha256(training)
      value
    })
    refresh_runs(dir)
    expect_error(ensure_runs_lineage(chain_runs(dir), dir), paste0("run_manifest.json: ", field))
  }
})

test_that("pořadí a úplnost foldů manifestu se kontroluje", {
  for (folds in list(list(), list(0L), list(1L, 0L), list(0L, 2L), list(0L, 0L))) {
    dir <- withr::local_tempdir()
    runs_chain(dir)
    path <- file.path(dir, "en-classical", "evaluation_manifest.json")
    change_json(path, function(value) {
      original <- value$folds[[1]]
      value$folds <- lapply(folds, function(k) { original$fold <- k; original })
      value
    })
    refresh_runs(dir)
    expect_error(ensure_runs_lineage(chain_runs(dir), dir), "fold")
  }
})

test_that("neplatná pole manifestu se odmítnou s kontextem", {
  for (field in c("row_id", "metrics_sha256", "dataset_sha256", "split_sha256")) {
    for (invalid in list(NULL, "", 1L, list("a", "b"))) {
      dir <- withr::local_tempdir()
      runs_chain(dir)
      path <- file.path(dir, "en-classical", "evaluation_manifest.json")
      change_json(path, function(value) { value[field] <- list(invalid); value })
      refresh_runs(dir)
      expect_error(ensure_runs_lineage(chain_runs(dir), dir), paste0(field, " musí být"))
    }
  }
})

test_that("opakovaný řádek a diagnóza se odmítnou před exportem", {
  dir <- withr::local_tempdir()
  runs_chain(dir)
  path <- file.path(dir, "runs.parquet")
  query <- sprintf("SELECT * FROM read_parquet('%s') UNION ALL SELECT * FROM read_parquet('%s') LIMIT 5", path, path)
  duplicate <- write_contract_parquet(query)
  withr::defer(unlink(duplicate))
  file.copy(duplicate, path, overwrite = TRUE)
  expect_error(write_runs_report(dir, file.path(dir, "out"), CANDIDATES_FIXTURE), "opakovaný")
  expect_false(dir.exists(file.path(dir, "out")))
})

test_that("neznámá diagnóza a neplatné label_cs se odmítnou", {
  for (value in list(NULL, "", 1L, list("a", "b"))) {
    dir <- withr::local_tempdir()
    path <- file.path(dir, "candidates.json")
    jsonlite::write_json(list(candidates = list(diabetes = list(label_cs = value))), path, auto_unbox = TRUE)
    expect_error(diagnosis_labels("diabetes", path), "label_cs")
    expect_error(diagnosis_labels("unknown", path), "label_cs")
  }
})

test_that("selhání exportu odstraní staré sidecary", {
  dir <- withr::local_tempdir()
  runs_chain(dir)
  out <- file.path(dir, "out")
  dir.create(out)
  files <- file.path(out, c("runs.tex", "runs.pdf", "runs.tex.meta.json", "runs.pdf.meta.json"))
  for (path in files) writeLines("stará verze", path)
  font_environment <- environment(theme_thesis)
  previous_font <- get("THESIS_FONT", envir = font_environment)
  withr::defer(assign("THESIS_FONT", previous_font, envir = font_environment))
  assign("THESIS_FONT", "Neexistující písmo", envir = font_environment)
  expect_error(write_runs_report(dir, out, CANDIDATES_FIXTURE), "install-libertinus.sh")
  expect_true(file.exists(files[1]))
  expect_false(any(file.exists(files[-1])))
})

test_that("CLI vyžaduje tři argumenty", {
  withr::local_dir("../../..")
  output <- suppressWarnings(system2("Rscript", "analysis/scripts/metrics-report.R", stdout = TRUE, stderr = TRUE))
  expect_equal(attr(output, "status"), 1L)
  expect_true(any(grepl("<experiment> <out> <candidates>", output, fixed = TRUE)))
})
