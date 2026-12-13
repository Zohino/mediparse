outcome_fixture <- function(env = parent.frame()) {
  diagnoses <- data.frame(hadm_id = c("h1", "h2", "h3", "h4", "h4", "h6"),
    icd_code = c("4019", "I10", "I10", "4019", "I10", "4019"),
    icd_version = c("9", "10", "10", "9", "10", "9"))
  notes <- notes_for(data.frame(hadm_id = paste0("h", 1:6)))
  notes$note_id <- paste0("n", 1:6)
  notes$subject_id <- c("s1", "s1", "s3", "s4", "s5", "s6")
  admissions <- data.frame(hadm_id = paste0("h", 1:6),
    admittime = c("2150-01-10 08:00:00", "2150-06-01 00:00:00", "2151-03-01 10:00:00",
      "2152-01-01 00:00:00", "2150-01-01 00:00:00", "2150-01-01 00:00:00"),
    dischtime = c("2150-01-12 20:00:00", "2150-06-05 00:00:00", "2151-03-02 10:00:00",
      "x", "2150-01-03 00:00:00", "2150-01-01 12:00:00"),
    admission_type = c("EW EMER.", "ELECTIVE", "NEW TYPE", NA, "URGENT", "URGENT"),
    admission_location = c("EMERGENCY ROOM", "PHYSICIAN REFERRAL", "EMERGENCY ROOM",
      NA, "CLINIC REFERRAL", "TRANSFER FROM HOSPITAL"),
    discharge_location = c("HOME", NA, "DIED", "HOME", "HOSPICE", "HOME"),
    hospital_expire_flag = c("0", "0", "1", "0", "1", "0"))
  patients <- data.frame(subject_id = c("s1", "s3", "s4", "s5", "s6"),
    dod = c("2151-01-12", "2151-03-02", NA, "2150-01-03", "2151-01-02"))
  omr <- data.frame(subject_id = c("s1", "s1", "s1", "s3", "s3", "s3", "s4", "s6", "s6", "s5"),
    chartdate = c("2150-01-11", "2150-05-20", "2150-06-05", "2151-01-30", "2151-01-29",
      "2151-03-01", "2152-01-01", "2149-01-01", "2150-01-01", "2150-01-01"),
    result_name = c("Blood Pressure", "Weight (Lbs)", "Weight", "BMI (kg/m2)", "Height",
      "eGFR", "Blood Pressure Sitting", "Height (Inches)", NA, "Blood Pressure"),
    result_value = c("120/80", "170", "80", "27.5", "170", ">60", "130/85", "65", "1", "110/70"))
  mimic_con(discharge = notes, diagnoses_icd = diagnoses, admissions = admissions,
    patients = patients, omr = omr, env = env)
}
