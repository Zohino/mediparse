test_that("Pareto kontrakt přijme nullable a odmítne chybějící sloupec, typ i zakázaný NULL", {
  actual <- read_pareto(PARETO_FIXTURE)
  expect_true(is.na(actual$inference_joules_per_note[2]))
  expect_true(is.na(actual$ablation[1]))
  expect_identical(actual$ablation[2], "strip")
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
  expect_identical(plot$scales$get_scales("x")$get_labels(c(1, 2, 3)), c("10", "100", paste0("1", NBSP, "000")))
  expect_equal(plot$theme$text$size, 11)
  expect_identical(plot$theme$text$family, "Libertinus Serif")
})

test_that("report zapíše šest tabulek, dvě PDF a sidecary s původem", {
  dir <- withr::local_tempdir()
  pareto_chain(dir)
  out <- file.path(dir, "out")
  result <- withVisible(write_pareto_report(dir, out))
  expect_false(result$visible)
  outputs <- c("pareto.tex", "pareto-model.tex", "pareto-training.tex", "pareto-hardware.tex", "pareto.pdf", "total-cost.tex", "total-cost.pdf", "incremental-cost.tex")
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

test_that("tabulka modelu převádí parametry na miliony a velikost na MiB", {
  table <- pareto_model_table(read_pareto(PARETO_FIXTURE))
  expect_identical(names(table), c("Řádek", "Parametry (mil.)", "Model (MiB)", "Studený start (s)"))
  expect_identical(table[["Parametry (mil.)"]], c("1,50", "2,00"))
  expect_identical(table[["Model (MiB)"]], c("2,00", "512"))
  expect_identical(table[["Studený start (s)"]], c("1,25", "3,50"))
})

test_that("kontrakt ceny zachová NULL a hlídá všechny nové sloupce", {
  data <- read_pareto(PARETO_FIXTURE)
  numeric <- c("training_energy_kwh", "training_cost_czk", "inference_cost_czk_per_note",
               "operation_matches_training_notes", "break_even_notes")
  expect_equal(data$training_energy_kwh[1], 1.52)
  expect_identical(data$break_even[1], "equal")
  expect_true(all(is.na(data[2, c(numeric, "break_even")])))
  for (field in c(numeric, "break_even", "ablation")) {
    for (change in c(sprintf("EXCLUDE (%s)", field),
                     sprintf("REPLACE (TRUE AS %s)", field))) {
      path <- write_contract_parquet(sprintf("SELECT * %s FROM read_parquet('%s')", change, PARETO_FIXTURE))
      withr::defer(unlink(path))
      expect_error(read_pareto(path), field)
    }
  }
})

test_that("tabulka ceny převádí jednotky a pojmenuje všechny vztahy k referenci", {
  data <- read_pareto(PARETO_FIXTURE)[rep(1, 6), ]
  data$break_even <- c("row_cheaper", "reference_cheaper", "row_pays_off", "reference_pays_off", "equal", NA)
  data$break_even_notes <- c(NA, NA, 1800000, 900000, NA, NA)
  table <- total_cost_table(data)
  expect_identical(names(table), c("Řádek", "Provoz (Kč/mil. zpráv)", "Trénink (kWh)", "Trénink (Kč)", "Provoz = trénink (tis. zpráv)", "Proti referenci"))
  expect_identical(table[["Trénink (kWh)"]], rep("1,52", 6))
  expect_identical(table[["Trénink (Kč)"]], rep("10,6", 6))
  expect_identical(table[["Provoz (Kč/mil. zpráv)"]], rep("0,500", 6))
  expect_identical(table[["Provoz = trénink (tis. zpráv)"]], rep("20000", 6))
  expect_identical(table[["Proti referenci"]], c("vždy levnější", "vždy dražší",
      "levnější od 1800 tis. zpráv", "dražší od 900 tis. zpráv", "stejná cena", "–"))
  data$break_even[1] <- "unknown"
  expect_error(total_cost_table(data), "unknown")
  missing <- total_cost_table(read_pareto(PARETO_FIXTURE))[2, ]
  expect_true(all(missing[-1] == "–"))
})

test_that("graf ceny ukazuje první rok a vynechá nezměřené řádky se zachováním tvaru", {
  data <- read_pareto(PARETO_FIXTURE)
  plot <- total_cost_figure(data)
  expect_equal(nrow(plot$data), 6)
  expect_true(all(plot$data$row_id == "smoketest"))
  point <- plot$data[plot$data$notes == 1e6, ]
  expect_equal(point$cost_czk, 11.14)
  points <- ggplot2::ggplot_build(plot)$data[[2]]
  original <- ggplot2::ggplot_build(pareto_figure(data))$data[[1]]
  expect_true(all(points$shape == original$shape[1]))
  expect_equal(points$x, 3:8)
  expect_equal(points$y, log10(10.64 + 10^(3:8) * 5e-7))
  expect_equal(plot$layers[[1]]$aes_params$linewidth, 0.3)
  expect_identical(plot$labels$x, "Zpráv za rok")
  expect_identical(plot$labels$y, "Elektřina za první rok (Kč)")
  expect_identical(plot$scales$get_scales("x")$get_labels(c(3, 4)),
                   c(paste0("1", NBSP, "000"), paste0("10", NBSP, "000")))
  expect_identical(plot$scales$get_scales("y")$get_labels(log10(c(0.5, 1000))),
                   c("0,5", paste0("1", NBSP, "000")))
})

test_that("oba grafy rozliší sedm řádků a tvary nezávisí na pořadí", {
  data <- read_pareto(PARETO_FIXTURE)[rep(1, 7), ]
  data$row_id <- paste0("synthetic-", 7:1)
  shapes <- row_shapes(data$row_id)
  expect_identical(names(shapes), sort(data$row_id))
  expect_setequal(unname(shapes), 0:6)
  for (plot in list(pareto_figure(data), total_cost_figure(data))) {
    points <- tail(ggplot2::ggplot_build(plot)$data, 1)[[1]]
    expect_setequal(points$shape, 0:6)
  }
})

test_that("report vynechá ablace ze všech tabulek i grafů a ověří jejich původ", {
  dir <- withr::local_tempdir()
  pareto_chain(dir)
  path <- file.path(dir, "pareto.parquet")
  changed <- write_contract_parquet(sprintf(
    "SELECT * REPLACE (0.03::DOUBLE AS training_cost_czk, 0.0000005::DOUBLE AS inference_cost_czk_per_note) FROM read_parquet('%s')", path))
  file.copy(changed, path, overwrite = TRUE)
  withr::defer(unlink(changed))
  out <- file.path(dir, "out")
  outputs <- write_pareto_report(dir, out)
  for (output in outputs[grepl("\\.(tex|pdf)$", outputs)]) {
    text <- if (grepl("\\.pdf$", output)) {
      system2("pdftotext", c(shQuote(output), "-"), stdout = TRUE)
    } else readLines(output)
    expect_true(any(grepl("en-classical", text, fixed = TRUE)))
    expect_false(any(grepl("en-classical-strip", text, fixed = TRUE)))
  }
  cat(" ", file = file.path(dir, "en-classical-strip", "evaluation_manifest.json"), append = TRUE)
  expect_error(write_pareto_report(dir, out), "evaluation_manifest_sha256")
})

test_that("graf odmítne víc řádků než dostupných tvarů", {
  expect_error(row_shapes(paste0("synthetic-", 1:8)), "řádků je 8")
})


test_that("přírůstková cena převádí neshody i poměry na tisíc a zachová nezměřeno", {
  data <- read_pareto(PARETO_FIXTURE)
  data$czk_per_avoided_mismatch[1] <- 0.0003406
  data$czk_per_avoided_false_negative[1] <- 0.0006314
  data$czk_per_avoided_false_positive[1] <- 0.00073952
  table <- incremental_cost_table(data)
  expect_identical(names(table), c("Řádek", "Neshody", "FN", "FP", "Provoz (Kč/mil. zpráv)",
      "Kč/1 000 odstr. neshod", "Kč/1 000 odstr. FN", "Kč/1 000 odstr. FP"))
  expect_identical(unname(unlist(table[1, 2:8])), c("625", "375", "250", "0,500", "0,341", "0,631", "0,740"))
  expect_true(all(table[2, 5:8] == "–"))
  for (field in c("false_negatives_per_note", "false_positives_per_note", "czk_per_avoided_mismatch", "czk_per_avoided_false_negative", "czk_per_avoided_false_positive")) {
    for (change in c(sprintf("EXCLUDE (%s)", field), sprintf("REPLACE (TRUE AS %s)", field))) {
      path <- write_contract_parquet(sprintf("SELECT * %s FROM read_parquet('%s')", change, PARETO_FIXTURE))
      withr::defer(unlink(path))
      expect_error(read_pareto(path), field)
    }
  }
})


test_that("doplňkové CPU zachová tvary všech hlavních řádků", {
  main <- c("d", "b", "a", "c")
  shapes <- row_shapes(c(main, "b (CPU)"))
  expect_identical(shapes[main], row_shapes(main)[main])
  expect_identical(names(shapes), c("a", "b", "c", "d", "b (CPU)"))
})
