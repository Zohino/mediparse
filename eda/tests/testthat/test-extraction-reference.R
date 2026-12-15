test_that("definice reference souhlasí s úplnou společnou fixture ICD", {
  con <- DBI::dbConnect(duckdb::duckdb())
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
  dx <- read_ccs("diagnoses")
  px <- read_ccs("procedures")
  gems <- function(name, version) {
    rows <- utils::read.table(project_path("resources", "icd", name), colClasses = "character")
    data.frame(code = rows$V1, version = version)
  }
  diagnoses <- unique(rbind(dx$map[c("code", "version")],
    gems("2018_I9gem.txt", 9L), gems("2018_I10gem.txt", 10L)))
  register <- function(rows, name) {
    rows$note_id <- paste0(rows$version, ":", rows$code)
    rows$hadm_id <- rows$note_id
    DBI::dbWriteTable(con, name, rows, temporary = TRUE)
  }
  register(diagnoses, "diagnosis_codes_input")
  register(unique(px$map[c("code", "version")]), "procedure_codes_input")
  terms <- read_extraction_terms(extraction_terms_path())
  pool <- read_candidates(candidates_path())
  factors <- terms$health_factors
  get <- function(query) DBI::dbGetQuery(con, paste("SELECT DISTINCT note_id, kandidat FROM", query))
  selected <- function(rows, keys) rows[rows$kandidat %in% keys, , drop = FALSE]
  pairs <- list(
    diagnoses = rbind(selected(get(ccs_pairs(con, dx,
      codes_without_prefixes(con, c(pool, factors)))), names(terms$diagnoses)),
      get(candidate_notes(con, pool))),
    symptoms = selected(get(symptom_pairs(con)), names(terms$symptoms)),
    procedures = selected(get(ccs_pairs(con, px, procedure_codes(con))), names(terms$procedures)),
    health_factors = get(candidate_notes(con, factors))
  )
  fixture <- jsonlite::read_json(project_path("tests", "fixtures", "extraction_reference", "icd-codes.json"))
  all <- do.call(rbind, lapply(names(pairs), function(cls) {
    rows <- unique(pairs[[cls]])
    data.frame(cls = cls, key = rows$kandidat,
      version = sub(":.*", "", rows$note_id), code = sub("^[^:]*:", "", rows$note_id))
  }))
  for (cls in names(fixture$codes)) {
    expect_setequal(unique(all$key[all$cls == cls]), names(fixture$codes[[cls]]))
    for (key in names(fixture$codes[[cls]])) {
      for (version in c("9", "10")) {
        expect_equal(sum(all$cls == cls & all$key == key & all$version == version),
          fixture$codes[[cls]][[key]][[version]], info = paste(cls, key, version))
      }
    }
  }
  all <- all[do.call(order, c(all, list(method = "radix"))), ]
  text <- paste0(paste(apply(all, 1, paste, collapse = "\t"), collapse = "\n"), "\n")
  expect_equal(nrow(all), fixture$pairs)
  expect_equal(DBI::dbGetQuery(con, "SELECT sha256(?) AS hash", params = list(text))$hash,
    fixture$pairs_sha256)
})

test_that("normalizace názvů léků souhlasí se společnou fixture", {
  cases <- jsonlite::read_json(project_path("tests", "fixtures", "extraction_reference", "drug-names.json"))
  terms <- read_extraction_terms(extraction_terms_path())
  con <- DBI::dbConnect(duckdb::duckdb())
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
  DBI::dbWriteTable(con, "raw", data.frame(raw = vapply(cases, `[[`, character(1), 1)))
  names <- drug_entity_names(con, terms$drugs)
  rows <- DBI::dbGetQuery(con, sprintf(
    "SELECT r.raw, e.kandidat FROM raw r LEFT JOIN %s e ON %s = e.name",
    names, sprintf(DRUG_NAME_SQL, "r.raw")))
  for (case in cases) {
    expect_equal(rows$kandidat[rows$raw == case[[1]]], if (is.null(case[[2]])) NA_character_ else case[[2]])
  }
})
