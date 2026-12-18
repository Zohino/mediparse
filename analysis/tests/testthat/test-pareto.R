PARETO_FIXTURE <- "../../../tests/fixtures/contracts/pareto.parquet"

pareto_chain <- function(dir) {
  runs_chain(dir)
  runs <- chain_runs(dir)
  rows <- unique(runs$row_id)
  cases <- paste(vapply(seq_along(rows), function(k) {
    values <- runs[runs$row_id == rows[k], , drop = FALSE][1, ]
    sprintf("SELECT * REPLACE ('%s' AS row_id, '%s' AS evaluation_manifest_sha256, '%s' AS metrics_sha256) FROM read_parquet('%s') WHERE row_id = '%s'",
            rows[k], values$evaluation_manifest_sha256, values$metrics_sha256,
            PARETO_FIXTURE, c("smoketest", "other")[k])
  }, character(1)), collapse = " UNION ALL ")
  write_contract_parquet(cases, file.path(dir, "pareto.parquet"))
}

test_that("Pareto kontrakt přijme nullable a odmítne chybějící sloupec, typ i zakázaný NULL", {
  actual <- read_pareto(PARETO_FIXTURE)
  expect_true(is.na(actual$inference_joules_per_note[2]))
  for (change in c("EXCLUDE (macro_f1)", "REPLACE ('wrong' AS macro_f1)", "REPLACE (NULL::DOUBLE AS macro_f1)")) {
    path <- write_contract_parquet(sprintf("SELECT * %s FROM read_parquet('%s')", change, PARETO_FIXTURE))
    withr::defer(unlink(path))
    expect_error(read_pareto(path), "macro_f1")
  }
})

test_that("tabulka převádí sekundy na ms, paměť na GiB a zachovává nezměřeno", {
  data <- read_pareto(PARETO_FIXTURE)
  data$inference_latency_p95_seconds[2] <- NA_real_
  data$inference_gpu_memory_with_model_bytes[1] <- 1.5 * 1024^3
  table <- pareto_table(data)
  expect_identical(table[["p95 (ms)"]], c("29,4", "–"))
  expect_identical(names(table), c("Řádek", "Macro-F1", "p50 (ms)", "p95 (ms)",
                                  "Zpráv/s", "J/zprávu", "RAM (GiB)", "VRAM (GiB)"))
  expect_identical(table[["RAM (GiB)"]], c("1,00", "–"))
  expect_identical(table[["VRAM (GiB)"]], c("1,50", "–"))
  training <- pareto_training_table(data)
  expect_identical(names(training), c("Řádek", "Trénink (h)", "GPU-h", "kWh GPU",
                                     "RAM (GiB)", "VRAM (GiB)", "Ladění (h)", "Pokusy"))
  expect_identical(training[["Trénink (h)"]], c("0,0556", "0,0833"))
  expect_identical(training[["RAM (GiB)"]], c("0,0977", "–"))
  expect_identical(pareto_hardware_table(data)[["Referenční stroj"]], c("ano", "ne"))
})

test_that("popisy strojů odstraňují značky a zachovají oddělení strojů", {
  machines <- c("Intel(R) Core(TM) Ultra 9 185H, 1× NVIDIA GeForce RTX 4050 Laptop GPU",
                "AMD EPYC 7543 32-Core Processor, 4× NVIDIA A40")
  labels <- c("Intel Core Ultra 9 185H, 1× RTX 4050", "AMD EPYC 7543, 4× A40")
  expect_identical(machine_label(machines), labels)
  expect_identical(machine_label(paste(machines, collapse = "; ")), paste(labels, collapse = "; "))
  expect_identical(machine_label("  AMD   EPYC 7543  "), "AMD EPYC 7543")
  data <- read_pareto(PARETO_FIXTURE)
  for (field in c("tuning_machines", "training_machines", "inference_machines")) data[[field]] <- machines
  hardware <- pareto_hardware_table(data)
  for (field in c("Ladění", "Trénink", "Inference")) expect_identical(hardware[[field]], labels)
})

test_that("graf rozliší šest překrývajících se řádků bez posunu hodnot", {
  data <- read_pareto(PARETO_FIXTURE)[rep(1, 6), ]
  data$row_id <- paste0("synthetic-", seq_len(6))
  plot <- pareto_figure(data)
  points <- ggplot2::ggplot_build(plot)$data[[1]]
  expect_setequal(points$shape, c(0, 1, 2, 3, 4, 5))
  expect_true(all(is.na(points$fill)))
  expect_equal(points$x, log10(data$inference_latency_p95_seconds * 1000))
  expect_equal(points$y, data$macro_f1)
  expect_identical(plot$scales$get_scales("x")$get_labels(c(1, 2, 3)), c("10", "100", "1000"))
  expect_equal(plot$theme$text$size, 11)
  expect_identical(plot$theme$text$family, "Libertinus Serif")
})

test_that("report zapíše čtyři tabulky, PDF a sidecary s původem", {
  dir <- withr::local_tempdir()
  pareto_chain(dir)
  out <- file.path(dir, "out")
  result <- withVisible(write_pareto_report(dir, out))
  expect_false(result$visible)
  outputs <- c("pareto.tex", "pareto-model.tex", "pareto-training.tex", "pareto-hardware.tex", "pareto.pdf")
  expect_setequal(basename(result$value), c(outputs, paste0(outputs, ".meta.json")))
  expect_true(all(file.exists(result$value)))
  for (name in outputs) {
    sidecar <- jsonlite::fromJSON(file.path(out, paste0(name, ".meta.json")), simplifyVector = FALSE)
    expect_identical(sidecar$input$sha256, coreutils_sha256(file.path(dir, "pareto.parquet")))
    expect_length(sidecar$evaluation_manifests, 2)
  }
  path <- file.path(out, "pareto.pdf")
  box <- grep("Page size", system2("pdfinfo", shQuote(path), stdout = TRUE), value = TRUE)
  size <- as.numeric(strsplit(trimws(sub("Page size:", "", box)), " +")[[1]][c(1, 3)])
  expect_equal(size[1], 16.5 / 2.54 * 72, tolerance = 1 / 467.7)
  expect_true(any(grepl("LibertinusSerif", system2("pdffonts", shQuote(path), stdout = TRUE))))
  cat(" ", file = file.path(dir, "en-classical", "evaluation_manifest.json"), append = TRUE)
  expect_error(write_pareto_report(dir, out), "evaluation_manifest_sha256")
})


test_that("tabulka modelu převádí parametry na miliony, velikost na MiB a sčítá studený start", {
  table <- pareto_model_table(read_pareto(PARETO_FIXTURE))
  expect_identical(names(table), c("Řádek", "Parametry (mil.)", "Model (MiB)", "Studený start (s)"))
  expect_identical(table[["Parametry (mil.)"]], c("1,50", "2,00"))
  expect_identical(table[["Model (MiB)"]], c("2,00", "512"))
  expect_identical(table[["Studený start (s)"]], c("1,25", "3,50"))
})
