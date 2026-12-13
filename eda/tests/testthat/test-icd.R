ranking_fixture <- function(env = parent.frame()) {
  codes <- rbind(
    bulk("I10", "10", 30),
    bulk("E119", "10", 12),
    bulk("E1165", "10", 10),
    bulk("K219", "10", 10),
    bulk("K210", "10", 10),
    bulk("Z99", "10", 3),
    bulk("4019", "9", 5)
  )
  titles <- data.frame(
    icd_code = c("I10", "E119", "E1165", "K219", "K210", "Z99", "4019"),
    icd_version = c("10", "10", "10", "10", "10", "10", "9"),
    long_title = c(
      "Hypertenze", "Diabetes bez komplikací", "Diabetes s hyperglykemií",
      "Reflux bez ezofagitidy", "Reflux s ezofagitidou", "Závislost na přístroji",
      "Hypertenze v9"
    ),
    stringsAsFactors = FALSE
  )
  diag_con(codes, titles = titles, env = env)
}

test_that("žebříček seskupí na tři znaky, seřadí podle zpráv a kódu a omezí na top", {
  con <- ranking_fixture()

  out <- diagnosis_ranking(con, 10L, top = 2)

  expect_equal(out$kod, c("I10", "E11"))
  expect_equal(out$n, c(30, 22))
  expect_equal(diagnosis_ranking(con, 10L)$kod, c("I10", "E11", "K21"))
})

test_that("žebříček má jmenovatele ze zpráv s kódem své verze", {
  con <- ranking_fixture()

  out <- diagnosis_ranking(con, 10L)

  expect_equal(out$podil, c(30, 22, 20) / 75)
})

test_that("název skupiny je název nejčastějšího plného kódu, při shodě nejmenšího", {
  con <- ranking_fixture()

  out <- diagnosis_ranking(con, 10L)

  expect_equal(out$nazev, c("Hypertenze", "Diabetes bez komplikací", "Reflux s ezofagitidou"))
  expect_named(out, c("kod", "nazev", "n", "podil"))
})

test_that("filtr předpon vybere jen kapitolu R, resp. 780–799", {
  codes <- rbind(
    bulk("R079", "10", 12),
    bulk("I10", "10", 20),
    bulk("7806", "9", 12),
    bulk("7999", "9", 11),
    bulk("4019", "9", 20)
  )
  con <- diag_con(codes)

  expect_equal(diagnosis_ranking(con, 10L, SYMPTOM_PREFIXES$icd10)$kod, "R07")
  expect_equal(diagnosis_ranking(con, 9L, SYMPTOM_PREFIXES$icd9)$kod, c("780", "799"))
})

test_that("práh popisku vynechá devět zpráv, pustí deset a neomezuje doplněk", {
  codes <- rbind(bulk("I10", "10", 30), bulk("Z99", "10", 9), bulk("E119", "10", 10))
  titles <- data.frame(
    icd_code = c("I10", "Z99", "E119"), icd_version = "10",
    long_title = c("Hypertenze", "Závislost na přístroji", "Diabetes"),
    stringsAsFactors = FALSE
  )
  con <- diag_con(codes, titles = titles)

  out <- diagnosis_ranking(con, 10L)

  expect_equal(out$kod, c("I10", "E11"))
  expect_equal(out$n, c(30, 10))
  expect_false(any(grepl("Z99|Závislost", unlist(out))))

  tight <- diag_con(rbind(bulk("I10", "10", 40), bulk("Z99", "10", 2)))
  tight_out <- diagnosis_ranking(tight, 10L)
  expect_equal(tight_out$kod, "I10")
  expect_equal(tight_out$n, 40)
  expect_equal(tight_out$podil, 40 / 42)
})

test_that("žebříček prázdného korpusu je prázdná tabulka", {
  out <- diagnosis_ranking(mimic_con(), 10L)

  expect_equal(nrow(out), 0L)
  expect_named(out, c("kod", "nazev", "n", "podil"))
})

test_that("éry se liší, když je prevalence v jedné víc než 1,5krát větší", {
  published <- data.frame(
    kandidat = c("hf", "dm", "ckd", "pn", "ami"),
    n = 100,
    n9 = c(30, 15, 0, 5, 10),
    n10 = c(10, 10, 20, 10, 10),
    celkem = 1000,
    celkem9 = 100,
    celkem10 = 100,
    stringsAsFactors = FALSE
  )

  out <- era_gaps(published)

  expect_equal(out$kind, "rozdily")
  expect_equal(out$gaps$kandidat, c("hf", "ckd", "pn"))
})

test_that("název skupiny nepochází z kódu pod prahem, jinak je neuvedeno", {
  codes <- rbind(
    bulk("K210", "10", 3), bulk("K211", "10", 3), bulk("K212", "10", 3), bulk("K213", "10", 3),
    bulk("I10", "10", 20)
  )
  titles <- data.frame(
    icd_code = c("K210", "K211", "K212", "K213", "I10"), icd_version = "10",
    long_title = c("Název A", "Název B", "Název C", "Název D", "Hypertenze"),
    stringsAsFactors = FALSE
  )
  con <- diag_con(codes, titles = titles)

  out <- diagnosis_ranking(con, 10L)

  expect_equal(out$kod, c("I10", "K21"))
  expect_equal(out$nazev, c("Hypertenze", "neuvedeno"))
  expect_false(any(grepl("Název", unlist(out))))
})

test_that("E-kódy ICD-9 se seskupují na čtyři znaky", {
  codes <- rbind(bulk("E8497", "9", 12), bulk("4019", "9", 20))
  con <- diag_con(codes)

  expect_equal(diagnosis_ranking(con, 9L)$kod, c("401", "E849"))
})

test_that("prázdný seznam předpon u žebříčku bere všechny kódy", {
  con <- diag_con(rbind(bulk("I10", "10", 20), bulk("E119", "10", 12)))

  expect_equal(diagnosis_ranking(con, 10L, character())$kod, c("I10", "E11"))
})

test_that("rozdíly ér bez zpráv ICD-9 nelze posoudit", {
  prevalence <- published_prevalence(c(a = 3))
  prevalence$n9 <- 0
  prevalence$n10 <- 3
  prevalence$celkem9 <- 0
  prevalence$celkem10 <- 5

  expect_equal(era_gaps(prevalence)$kind, "nelze")
})


test_that("mapa CCS diagnóz zachovává počty, kategorie a oficiální popisky", {
  ccs <- read_ccs("diagnoses")
  expect_equal(sum(ccs$map$version == 9L), 15072)
  expect_equal(sum(ccs$map$version == 10L), 72446)
  expect_equal(nrow(ccs$labels), 285L)
  expect_equal(ccs$icd10_missing, c("150", "260"))
  expect_equal(ccs$map$kategorie[ccs$map$code == "4019" & ccs$map$version == 9L], "98")
  expect_equal(ccs$map$kategorie[ccs$map$code == "I10" & ccs$map$version == 10L], "98")
  expect_equal(ccs$labels$nazev[ccs$labels$kategorie == "98"], "Essential hypertension")
  expect_false(any(grepl("'|^ | $", c(ccs$map$code, ccs$map$kategorie))))
})
