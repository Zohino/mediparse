UNLINKED_EXPRESSIONS_FIXTURE <- "../../../tests/fixtures/contracts/unlinked_expressions.parquet"

unlinked_test_manifest <- function(path) {
  list(
    expressions_sha256 = coreutils_sha256(path), notes = 100L,
    cohort_sha256 = strrep("a", 64),
    configs_sha256 = list(terms = strrep("b", 64), candidates = strrep("c", 64)),
    links = list(
      problem = list(linked = 11L, unlinked = 20L),
      test = list(linked = 0L, unlinked = 10L),
      treatment = list(linked = 0L, unlinked = 15L)
    )
  )
}

test_that("kontrakt výrazů odmítá chybějící sloupec, jiný typ a NULL T6", {
  for (field in names(UNLINKED_EXPRESSIONS_COLUMNS)) {
    for (change in c(sprintf("EXCLUDE (%s)", field), sprintf("REPLACE (TRUE AS %s)", field),
                     sprintf("REPLACE (NULL::%s AS %s)", UNLINKED_EXPRESSIONS_COLUMNS[[field]], field))) {
      path <- write_contract_parquet(sprintf(
        "SELECT * %s FROM read_parquet('%s')", change, UNLINKED_EXPRESSIONS_FIXTURE
      ))
      withr::defer(unlink(path))
      expect_error(read_unlinked_expressions(path), field)
    }
  }
})

test_that("ruční orákulum T6 dává podíly zpráv, úseků mimo slovník a pokrytí", {
  rows <- read_unlinked_expressions(UNLINKED_EXPRESSIONS_FIXTURE)
  expressions <- stats::setNames(rep(list(rows), 2), UNLINKED_MODELS)
  manifests <- stats::setNames(rep(list(unlinked_test_manifest(UNLINKED_EXPRESSIONS_FIXTURE)), 2), UNLINKED_MODELS)
  table <- unlinked_expressions_table(expressions, list(`stanza-i2b2` = 100L, `clinical-mobilebert` = 100L))
  expect_identical(nrow(table), 30L)
  expect_false(anyDuplicated(names(table)) > 0L)
  expect_identical(table$Typ, c("Problém", rep("", 9), "Vyšetření", rep("", 9), "Léčba", rep("", 9)))
  expect_identical(unname(unlist(table[1, ])), c("Problém", "xyzzy sign", "10 (10,0)", "xyzzy sign", "10 (10,0)"))
  expect_identical(unname(unlist(table[2, ])), c("", "–", "", "–", ""))
  counts <- unlinked_counts_table(expressions, manifests)
  expect_identical(unname(unlist(counts[1, ])), c("Stanza", "Problém", "11", "20", "64,5", "1", "55,0"))
  expect_identical(counts$Cesta, rep(c("Stanza", "ClinicalMobileBERT"), each = 3))
  expressions[["clinical-mobilebert"]] <- rows[FALSE, ]
  table <- unlinked_expressions_table(expressions, list(`stanza-i2b2` = 100L, `clinical-mobilebert` = 100L))
  expect_identical(unname(unlist(table[1, ])), c("Problém", "xyzzy sign", "10 (10,0)", "–", ""))
})

test_that("export escapuje výrazy, otiskuje čtyři vstupy a odmítá změněný parquet T6", {
  dir <- withr::local_tempdir()
  out <- file.path(dir, "out")
  paths <- file.path(dir, paste0(UNLINKED_MODELS, ".parquet"))
  manifests <- file.path(dir, paste0(UNLINKED_MODELS, ".json"))
  for (i in seq_along(paths)) {
    file.copy(UNLINKED_EXPRESSIONS_FIXTURE, paths[i])
    jsonlite::write_json(unlinked_test_manifest(paths[i]), manifests[i], auto_unbox = TRUE)
  }
  result <- withVisible(write_unlinked_expressions_report(dir, out))
  expect_false(result$visible)
  expect_true(all(file.exists(result$value)))
  expect_setequal(basename(result$value), c("unlinked-expressions.tex", "unlinked-counts.tex",
                                           "unlinked-expressions.tex.meta.json", "unlinked-counts.tex.meta.json"))
  tex <- paste(readLines(file.path(out, "unlinked-expressions.tex")), collapse = "\n")
  expect_true(grepl("\\texttt{\\_\\_\\_ mg}", tex, fixed = TRUE))
  for (name in c("unlinked-expressions", "unlinked-counts")) {
    sidecar <- jsonlite::fromJSON(file.path(out, paste0(name, ".tex.meta.json")), simplifyVector = FALSE)
    expect_identical(vapply(sidecar$inputs, function(input) input$sha256, character(1)),
                     vapply(c(paths, manifests), coreutils_sha256, character(1), USE.NAMES = FALSE))
  }
  for (field in c("cohort_sha256", "configs_sha256")) {
    manifest <- unlinked_test_manifest(paths[2])
    if (field == "configs_sha256") {
      manifest[[field]]$terms <- strrep("d", 64)
    } else {
      manifest[[field]] <- strrep("d", 64)
    }
    jsonlite::write_json(manifest, manifests[2], auto_unbox = TRUE)
    expect_error(write_unlinked_expressions_report(dir, out), field)
    jsonlite::write_json(unlinked_test_manifest(paths[2]), manifests[2], auto_unbox = TRUE)
  }
  cat(" ", file = paths[1], append = TRUE)
  expect_error(write_unlinked_expressions_report(dir, out), "expressions_sha256")
})

test_that("shodné četnosti se řadí bajtově i pod anglickým locale", {
  locale <- suppressWarnings(withr::with_collate("en_US.UTF-8", Sys.getlocale("LC_COLLATE")))
  skip_if(!locale %in% c("en_US.UTF-8", "en_US.utf8"), "Locale en_US.UTF-8 není dostupné.")
  rows <- data.frame(mention_type = "problem", expression = c(letters[9:1], "___ mg", "5 mg"),
                     notes = 10L, mentions = 10L)
  expressions <- stats::setNames(rep(list(rows), 2), UNLINKED_MODELS)
  withr::with_collate("en_US.UTF-8", {
    table <- unlinked_expressions_table(expressions, list(`stanza-i2b2` = 100L, `clinical-mobilebert` = 100L))
    for (model in UNLINKED_MODELS) {
      expect_identical(table[1:10, model], c("5 mg", "___ mg", letters[1:8]))
    }
  })
})
