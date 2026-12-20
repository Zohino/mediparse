EMAR_DRUGS <- list(acetaminophen = list(names = "acetaminophen"),
  heparin = list(names = "heparin"))

EMAR_PATIENTS <- data.frame(subject_id = paste0("S", 1:5),
  anchor_year_group = c("2011 - 2013", "2008 - 2010", "2014 - 2016", "2014 - 2016", "2011 - 2013"))

emar_fixture <- function(patients = EMAR_PATIENTS, env = parent.frame()) {
  use_drug_names(c(Acetaminophen = "acetaminophen", Heparin = "heparin"), env)
  notes <- text_notes(paste0(corpus_padding(paste0("H", 1:6)), "emar"))
  notes$note_id <- paste0("N", 1:6)
  notes$hadm_id <- paste0("H", 1:6)
  notes$subject_id <- c("S1", "S2", "S3", "S4", "S1", "S5")
  mimic_con(env = env, discharge = notes,
    diagnoses_icd = data.frame(hadm_id = paste0("H", 1:6), icd_code = "Z99", icd_version = "10"),
    patients = patients,
    prescriptions = data.frame(hadm_id = c("H1", "H1", "H2", "H3", "H3", "H4", "H4", "H5", "H6"),
      drug = c("Acetaminophen", "Heparin", "Acetaminophen", "Heparin", "Acetaminophen",
        "Acetaminophen", "Heparin", "Heparin", "Acetaminophen"), drug_type = "MAIN",
      pharmacy_id = c("1", "2", "3", "4", "5", "6", "8", "7", "9"),
      poe_id = c("P1", "P2", "P3", "P4", "P5", "P6", NA, "P7", "P9")),
    emar = data.frame(hadm_id = c("H1", "H1", "H3", "H3", "H4", "H4", NA),
      pharmacy_id = c("1", "2", NA, "5", "6", "8", "9"),
      poe_id = c("P1", "P2", "P4", "P5", "P6", "P10", "P9"),
      event_txt = c("Administered", "Not Given", "Delayed Administered", "Confirmed",
        "Not Applied", "Applied", "Administered")))
}

test_that("pokrytí emar počítá zprávy po obdobích ukotvení", {
  con <- emar_fixture()
  expect_equal(emar_coverage(con), data.frame(
    obdobi = c("2008 - 2010", "2011 - 2013", "2014 - 2016"),
    zpravy = c(1, 3, 2), pokryte = c(0, 2, 2)))
})

test_that("dvojice entit se navážou přes pharmacy_id i poe_id", {
  con <- emar_fixture()
  flags <- emar_pair_flags(con)
  expect_equal(emar_entities(con, flags, EMAR_DRUGS), data.frame(
    kandidat = c("acetaminophen", "heparin"), predpis = c(5, 4),
    pokryte = c(4, 3), zaznam = c(4, 3), podani = c(2, 2)))
})

test_that("více názvů a objednávek tvoří jednu dvojici i při změně slovníku", {
  con <- emar_fixture()
  emar_pair_flags(con)
  drugs <- list(combined = list(names = c("acetaminophen", "heparin")),
    absent = list(names = "absent"))
  use_drug_names(c(Acetaminophen = "combined", Heparin = "combined"))
  expect_equal(emar_entities(con, emar_pair_flags(con), drugs), data.frame(
    kandidat = c("absent", "combined"), predpis = c(0, 6),
    pokryte = c(0, 4), zaznam = c(0, 4), podani = c(0, 4)))
})

test_that("souhrn sčítá dvojice entit", {
  con <- emar_fixture()
  flags <- emar_pair_flags(con)
  expect_equal(emar_summary(emar_entities(con, flags, EMAR_DRUGS)),
    data.frame(predpis = 9, pokryte = 7, zaznam = 7, podani = 4))
})

test_that("podání po obdobích", {
  con <- emar_fixture()
  expect_equal(emar_periods(con, emar_pair_flags(con)), data.frame(
    obdobi = c("2008 - 2010", "2011 - 2013", "2014 - 2016"),
    predpis = c(1, 4, 4), pokryte = c(0, 3, 4), zaznam = c(0, 3, 4), podani = c(0, 2, 2)))
})

test_that("predikát podání zařadí hodnoty event_txt podle rozhodnutí", {
  yes <- c("Administered", "Delayed Administered", "Partial Administered",
    "Administered Bolus from IV Drip", "Administered in Other Location", "Applied",
    "Applied in Other Location", "Removed Existing / Applied New", "Started", "Restarted",
    "Delayed Started", "Started in Other Location", "administered")
  no <- c("Not Given", "Not Given per Sliding Scale", "Not Applied", "Not Started",
    "Not Confirmed", "Not Flushed", "Not Stopped", "Not Removed", "Not Assessed", "Not Read",
    "Confirmed", "Delayed Confirmed", "Confirmed in Other Location", "Delayed", " in Other Location",
    "Flushed", "Delayed Flushed", "Flushed in Other Location", "Hold Dose", "Stopped",
    "Stopped - Unscheduled", "Stopped As Directed", "Stopped in Other Location",
    "Stopped - Unscheduled in Other Location", "Delayed Stopped", "Assessed", "Delayed Assessed",
    "Removed", "Infusion Reconciliation", "Infusion Reconciliation Not Done", "Rate Change", "Read", NA)
  con <- mimic_con()
  values <- paste0("(", DBI::dbQuoteString(con, c(yes, no)), ")", collapse = ", ")
  out <- DBI::dbGetQuery(con, sprintf(
    "SELECT %s AS podani FROM (VALUES %s) AS events(event_txt)", ADMINISTRATION_SQL, values))
  expect_equal(out$podani, c(rep(TRUE, length(yes)), rep(FALSE, length(no))))
})

test_that("hodnoty event_txt pod deseti zprávami jdou do koše", {
  rows <- data.frame(hadm_id = c(paste0("h", 1:19), paste0("h", 11:13), "h11", "h18", "h19", "h20"),
    event_txt = c(rep("Administered", 10), rep("Rare Value", 12), "Other Rare", NA, NA, "Rare Value"))
  notes <- text_notes(corpus_padding(paste0("h", 1:20)))
  notes$hadm_id <- paste0("h", 1:20)
  con <- mimic_con(discharge = notes,
    diagnoses_icd = data.frame(hadm_id = paste0("h", 1:19), icd_code = "Z99", icd_version = "10"),
    emar = rows)
  expect_equal(emar_events(con), data.frame(
    kategorie = c("Administered", HIDDEN_LABEL, UNKNOWN_LABEL), n = c(10, 9, 2)))
})

test_that("prázdné tabulky dají nulové pokrytí, entity a události", {
  con <- mimic_con()
  use_drug_names(c(Acetaminophen = "acetaminophen", Heparin = "heparin"))
  expect_equal(nrow(emar_coverage(con)), 0L)
  entities <- emar_entities(con, emar_pair_flags(con), EMAR_DRUGS)
  expect_equal(entities, data.frame(kandidat = c("acetaminophen", "heparin"),
    predpis = c(0, 0), pokryte = c(0, 0), zaznam = c(0, 0), podani = c(0, 0)))
  expect_equal(emar_summary(entities), data.frame(predpis = 0, pokryte = 0, zaznam = 0, podani = 0))
  expect_equal(nrow(emar_events(con)), 0L)
})

test_that("chybějící pacient má neznámé období za známými obdobími", {
  con <- emar_fixture(patients = EMAR_PATIENTS[1:4, ])
  expect_equal(emar_coverage(con), data.frame(
    obdobi = c("2008 - 2010", "2011 - 2013", "2014 - 2016", "neznámé"),
    zpravy = c(1, 2, 2, 1), pokryte = c(0, 1, 2, 1)))
  expect_equal(emar_periods(con, emar_pair_flags(con)), data.frame(
    obdobi = c("2008 - 2010", "2011 - 2013", "2014 - 2016", "neznámé"),
    predpis = c(1, 3, 4, 1), pokryte = c(0, 2, 4, 1), zaznam = c(0, 2, 4, 1), podani = c(0, 1, 2, 1)))
})

test_that("různé surové názvy se sečtou po látce a proplach určuje jen pokrytí", {
  use_drug_names(c(`Lasix 40 mg` = "furosemide", Furosemide = "furosemide", Heparin = "heparin"))
  notes <- text_notes(corpus_padding(c("H1", "H2")))
  notes$hadm_id <- c("H1", "H2")
  con <- mimic_con(discharge = notes,
    diagnoses_icd = data.frame(hadm_id = c("H1", "H2"), icd_code = "Z99", icd_version = "10"),
    prescriptions = data.frame(hadm_id = c("H1", "H1", "H2", "H2"),
      drug = c("Lasix 40 mg", "Furosemide", "Heparin", "Heparin Flush"),
      pharmacy_id = as.character(1:4), drug_type = "MAIN"),
    emar = data.frame(hadm_id = c("H1", "H1", NA), pharmacy_id = c("1", "2", "4"),
      event_txt = c("Administered", "Not Given", "Administered")))
  drugs <- list(furosemide = list(), heparin = list())
  expect_equal(emar_entities(con, emar_pair_flags(con), drugs), data.frame(
    kandidat = c("furosemide", "heparin"), predpis = c(1, 1), pokryte = c(1, 1),
    zaznam = c(1, 0), podani = c(1, 0)))
})
