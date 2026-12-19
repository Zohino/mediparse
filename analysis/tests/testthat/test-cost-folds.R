test_that("kontrakt foldů hlídá chybějící sloupce, typy i zakázaný NULL", {
  data <- read_cost_folds(COST_FOLDS_FIXTURE)
  expect_equal(data$fold, c(0, 1, 0))
  expect_true(all(is.na(data[3, setdiff(COST_FOLDS_NULLABLE, "ablation")])))
  expect_identical(data$ablation, c(NA_character_, NA_character_, "strip"))
  for (field in names(COST_FOLDS_COLUMNS)) {
    changes <- c(sprintf("EXCLUDE (%s)", field), sprintf("REPLACE (TRUE AS %s)", field))
    if (!field %in% COST_FOLDS_NULLABLE) {
      changes <- c(changes, sprintf("REPLACE (NULL::%s AS %s)", COST_FOLDS_COLUMNS[[field]], field))
    }
    for (change in changes) {
      path <- write_contract_parquet(sprintf("SELECT * %s FROM read_parquet('%s')", change, COST_FOLDS_FIXTURE))
      withr::defer(unlink(path))
      expect_error(read_cost_folds(path), field)
    }
  }
})

test_that("rozsah používá medián a krajní foldy a zachová chybějící měření", {
  data <- read_cost_folds(COST_FOLDS_FIXTURE)[rep(1, 3), ]
  data$inference_joules_per_note <- c(1, 2, 10)
  table <- cost_folds_table(data)
  energy <- table[table$Veličina == "Energie (J/zprávu)", ]
  expect_identical(unname(unlist(energy[3:5])), c("2,00", "1,00", "10,0"))
  capacity <- table[table$Veličina == "Kapacita (mil. zpráv/den)", ]
  expect_true(all(capacity[3:5] == "21,6"))
  data$inference_joules_per_note[1] <- NA_real_
  energy <- cost_folds_table(data)
  expect_true(all(energy[energy$Veličina == "Energie (J/zprávu)", 3:5] == "–"))
  data$inference_cost_czk_per_note <- c(1, 2, 10) / 1e6
  expect_identical(cost_sensitivity_table(data)[["Základ"]], "2,00")
  data$inference_cost_czk_per_note[1] <- NA_real_
  expect_identical(cost_sensitivity_table(data)[["Základ"]], "–")
})

test_that("graf má bod za fold a scénář a zachová tvary nezměřených řádků", {
  data <- read_cost_folds(COST_FOLDS_FIXTURE)
  plot <- cost_sensitivity_figure(data)
  points <- ggplot2::ggplot_build(plot)$data[[1]]
  expect_equal(nrow(points), 8)
  expect_true(all(points$shape == row_shapes(data$row_id)[["smoketest"]]))
  expect_equal(sort(points$x), sort(log10(c(0.6440972, 0.3864583, 0.875, 1.225, 0.33125, 0.19875, 0.99375, 0.59625))))
  expect_equal(as.numeric(points$y), rep(4:1, each = 2))
  expect_identical(plot$labels$x, "Elektřina na milion zpráv (Kč)")
  expect_identical(plot$theme$text$family, "Libertinus Serif")
})

test_that("report ověří i ablace, vyřadí je a zapíše tři výstupy se sidecary", {
  dir <- withr::local_tempdir()
  cost_folds_chain(dir)
  out <- file.path(dir, "out")
  result <- withVisible(write_cost_folds_report(dir, out))
  outputs <- c("cost-folds.tex", "cost-sensitivity.tex", "cost-sensitivity.pdf")
  expect_false(result$visible)
  expect_setequal(basename(result$value), c(outputs, paste0(outputs, ".meta.json")))
  expect_true(all(file.exists(result$value)))
  for (name in outputs) {
    sidecar <- jsonlite::fromJSON(file.path(out, paste0(name, ".meta.json")), simplifyVector = FALSE)
    expect_identical(sidecar$input$sha256, coreutils_sha256(file.path(dir, "cost_folds.parquet")))
    expect_length(sidecar$evaluation_manifests, 2)
    text <- if (grepl("\\.pdf$", name)) system2("pdftotext", c(shQuote(file.path(out, name)), "-"), stdout = TRUE) else readLines(file.path(out, name))
    expect_true(any(grepl("en-classical", text, fixed = TRUE)))
    expect_false(any(grepl("en-classical-strip", text, fixed = TRUE)))
  }
  cat(" ", file = file.path(dir, "en-classical-strip", "evaluation_manifest.json"), append = TRUE)
  expect_error(write_cost_folds_report(dir, out), "evaluation_manifest_sha256")
})
