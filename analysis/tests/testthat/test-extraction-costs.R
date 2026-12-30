EXTRACTION_COSTS_FIXTURE <- "../../../tests/fixtures/contracts/extraction_costs.parquet"

test_that("kontrakt nákladů extrakce hlídá sloupce, typy i nepovolený NULL", {
  for (field in names(EXTRACTION_COSTS_COLUMNS)) {
    changes <- c(sprintf("EXCLUDE (%s)", field), sprintf("REPLACE (TRUE AS %s)", field))
    if (!field %in% EXTRACTION_COSTS_NULLABLE) {
      changes <- c(changes, sprintf("REPLACE (NULL::%s AS %s)", EXTRACTION_COSTS_COLUMNS[[field]], field))
    }
    for (change in changes) {
      path <- write_contract_parquet(sprintf("SELECT * %s FROM read_parquet('%s')", change, EXTRACTION_COSTS_FIXTURE))
      withr::defer(unlink(path))
      expect_error(read_extraction_costs(path), field)
    }
  }
})

test_that("ruční hodnoty T5 dávají milisekundy, propustnost, jouly a Kč za milion", {
  table <- extraction_costs_table(read_extraction_costs(EXTRACTION_COSTS_FIXTURE))
  expect_identical(names(table), c("Cesta", "Zařízení", "Latence p50 (ms)", "Latence p95 (ms)",
                                  "Propustnost (zpráv/s)", "Energie (J/zprávu)", "Cena (Kč/mil. zpráv)"))
  expect_identical(unname(unlist(table[1, ])), c("Pravidla", "CPU", "100", "300", "3,33", "12,0", "23,4"))
  expect_identical(unname(unlist(table[2, c(6, 7)])), c("–", "–"))
  data <- read_extraction_costs(EXTRACTION_COSTS_FIXTURE)[1, ]
  data$device <- "cuda"
  data$notes_per_second <- NA_real_
  expect_identical(extraction_costs_table(data)$Zařízení, "GPU")
  expect_identical(extraction_costs_table(data)[[5]], "–")
})

test_that("sazba ověří JSON a sidecar otiskne všechny vstupy", {
  dir <- withr::local_tempdir()
  out <- file.path(dir, "out")
  costs <- read_extraction_costs(EXTRACTION_COSTS_FIXTURE)
  measurements <- file.path(dir, paste0(costs$method, "-", costs$device, ".json"))
  for (path in measurements) writeLines("{}", path)
  hashes <- vapply(measurements, coreutils_sha256, character(1))
  write_contract_parquet(sprintf(
    "SELECT * REPLACE (CASE method WHEN 'rules' THEN '%s' ELSE '%s' END AS costs_sha256) FROM read_parquet('%s')",
    hashes[1], hashes[2], EXTRACTION_COSTS_FIXTURE
  ), file.path(dir, "costs.parquet"))
  result <- withVisible(write_extraction_costs_report(dir, out))
  expect_false(result$visible)
  expect_true(all(file.exists(result$value)))
  expect_setequal(basename(result$value), c("extraction-costs.tex", "extraction-costs.tex.meta.json"))
  sidecar <- jsonlite::fromJSON(file.path(out, "extraction-costs.tex.meta.json"), simplifyVector = FALSE)
  expect_identical(vapply(sidecar$inputs, function(input) input$sha256, character(1)),
                   vapply(c(file.path(dir, "costs.parquet"), measurements), coreutils_sha256, character(1), USE.NAMES = FALSE))
  cat(" ", file = measurements[1], append = TRUE)
  expect_error(write_extraction_costs_report(dir, out), "costs_sha256")
})
