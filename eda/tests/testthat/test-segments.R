OTHER <- OTHER_SECTION

test_that("segment_corpus naplní tabulku jen zprávami vstupního korpusu", {
  texts <- c("Allergies:\nnone\n", "Chief Complaint:\npain\n")
  notes <- text_notes(paste0(strrep("x", SHORT_LIMIT), "\n", texts))
  notes$hadm_id <- c("h1", "h2")
  icd <- data.frame(hadm_id = "h1", icd_code = "Z99", icd_version = "10", stringsAsFactors = FALSE)
  short <- text_notes("Allergies:\nnone\n", prefix = "krátká")
  short$hadm_id <- "h1"
  con <- mimic_con(discharge = rbind(notes, short), diagnoses_icd = icd)
  name <- fixture_segments(con)
  out <- DBI::dbGetQuery(con, sprintf("SELECT * FROM %s ORDER BY note_id, position", name))

  expect_equal(name, SECTIONS_TABLE)
  expect_equal(unique(out$note_id), "n1")
  expect_equal(out$section, c(OTHER, "allergies"))
  expect_equal(sum(out$span_chars), nchar(notes$text[[1]]))
})

test_that("segment_corpus nad prázdným korpusem vytvoří prázdnou typovanou tabulku", {
  con <- mimic_con()
  name <- fixture_segments(con)
  out <- DBI::dbGetQuery(con, sprintf("SELECT * FROM %s", name))

  expect_equal(names(out), names(SECTION_COLUMNS))
  expect_equal(nrow(out), 0L)
})

mini_lexicon <- function(keys = c("a", "b", "c", "d"), diagnostic = character()) {
  list(
    sections = data.frame(
      sekce = keys, label_cs = toupper(keys), synonymum = paste(keys, "x"),
      diagnostic = keys %in% diagnostic, stringsAsFactors = FALSE
    ),
    preamble = "Name"
  )
}

# Zprávy jako pojmenovaný seznam sekcí v pořadí textu; délky těl a hlavičky se dají zadat zvlášť.
sections_frame <- function(notes, span = 10L, body = 5L) {
  rows <- lapply(names(notes), function(id) {
    sections <- notes[[id]]
    data.frame(
      note_id = id, position = seq_along(sections) - 1L, section = sections,
      span_chars = rep_len(as.integer(span), length(sections)),
      body_chars = rep_len(as.integer(body), length(sections)),
      body_masked = FALSE, body_start = 0L, body_end = 0L,
      stringsAsFactors = FALSE
    )
  })
  do.call(rbind, rows)
}

sections_con <- function(notes, env = parent.frame(), ...) {
  con <- mimic_con(env = env)
  frame <- if (length(notes) == 0L) {
    read_contract_table(file.path(CONTRACT_FIXTURES, "note_sections.parquet"), SECTION_COLUMNS)[FALSE, ]
  } else {
    sections_frame(notes, ...)
  }
  DBI::dbWriteTable(con, SECTIONS_TABLE, frame, temporary = TRUE, overwrite = TRUE)
  con
}

ORDERED_NOTES <- list(
  n1 = c(OTHER, "a", "b", "c"),
  n2 = c("a", "b", "c"),
  n3 = c("a", "c", "b"),
  n4 = c("b", "a"),
  n5 = c("a"),
  n6 = c(OTHER, "a", "b", "d")
)

test_that("kostra: pokrytí, medián a IQR pozice mezi rozpoznanými sekcemi bez other", {
  con <- sections_con(ORDERED_NOTES)
  skeleton <- section_skeleton(con, mini_lexicon())
  row <- function(key) skeleton[skeleton$sekce == key, ]

  expect_equal(nrow(skeleton), 4L)
  expect_equal(row("a")$n, 6)
  expect_equal(row("a")$celkem, 6)
  expect_equal(c(row("a")$median, row("a")$iqr), c(0, 0))
  expect_equal(c(row("b")$median, row("b")$iqr), c(1, 0))
  expect_equal(c(row("c")$median, row("c")$iqr), c(2, 0.5))
})

test_that("kostra: pořadí podle mediánu, sekce pod pokrytím zůstane v tabulce mimo kostru", {
  skeleton <- section_skeleton(sections_con(ORDERED_NOTES), mini_lexicon())

  expect_equal(skeleton$sekce, c("a", "b", "c", "d"))
  expect_equal(skeleton$v_kostre, c(TRUE, TRUE, TRUE, FALSE))
  expect_equal(skeleton$kostra, c(1, 2, 3, NA))
})

test_that("kostra: shodný medián i pokrytí rozhodne pořadí v lexikonu", {
  tie <- list(n1 = c("a", "b"), n2 = c("b", "a"))

  expect_equal(section_skeleton(sections_con(tie), mini_lexicon(c("a", "b")))$sekce, c("a", "b"))
  expect_equal(section_skeleton(sections_con(tie), mini_lexicon(c("b", "a")))$sekce, c("b", "a"))
})

test_that("kostra: shodný medián se rozhodne sestupným pokrytím", {
  notes <- list(n1 = c("a", "b"), n2 = c("b", "a"), n3 = c("b"), n4 = c("a"))
  skeleton <- section_skeleton(sections_con(notes), mini_lexicon(c("b", "a")))
  expect_equal(skeleton$sekce, c("b", "a"))
  notes$n5 <- "a"
  skeleton <- section_skeleton(sections_con(notes), mini_lexicon(c("b", "a")))
  expect_equal(skeleton$sekce, c("a", "b"))
})

test_that("kostra: other pozice neovlivní", {
  with_other <- list(n1 = c(OTHER, "a", "b"), n2 = c(OTHER, "a", "b"))
  without <- list(n1 = c("a", "b"), n2 = c("a", "b"))
  lexicon <- mini_lexicon(c("a", "b"))

  expect_equal(
    section_skeleton(sections_con(with_other), lexicon),
    section_skeleton(sections_con(without), lexicon)
  )
})

test_that("konzistence: prohozené sekce kostry snižují podíl, jediná sekce kostry se nepočítá", {
  con <- sections_con(ORDERED_NOTES)
  skeleton <- section_skeleton(con, mini_lexicon())
  consistency <- order_consistency(con, skeleton)

  expect_equal(consistency$posuzovano, 5)
  expect_equal(consistency$v_poradi, 3)
})

test_that("precedence: podíly pro známé dvojice, součet dvojice je 1", {
  con <- sections_con(ORDERED_NOTES)
  skeleton <- section_skeleton(con, mini_lexicon())
  precedence <- section_precedence(con, skeleton)
  cell <- function(row, column) precedence[precedence$radek == row & precedence$sloupec == column, ]

  expect_equal(nrow(precedence), 6L)
  expect_equal(cell("a", "b")$podil, 0.8)
  expect_equal(cell("a", "b")$n_obou, 5)
  expect_equal(cell("a", "c")$podil, 1)
  expect_equal(cell("b", "c")$podil, 2 / 3)
  expect_equal(cell("b", "a")$podil + cell("a", "b")$podil, 1)
  expect_equal(cell("c", "b")$podil + cell("b", "c")$podil, 1)
  expect_false(any(precedence$radek == precedence$sloupec))
})

test_that("precedence: dvojice bez společné zprávy je NA", {
  con <- sections_con(list(n1 = "a", n2 = "a", n3 = "b", n4 = "b"))
  skeleton <- section_skeleton(con, mini_lexicon(c("a", "b")))
  precedence <- section_precedence(con, skeleton)

  expect_equal(nrow(precedence), 2L)
  expect_true(all(is.na(precedence$podil)))
  expect_equal(precedence$n_obou, c(0, 0))
})

test_that("kostra nad prázdnou tabulkou: žádná sekce v kostře a věta nelze posoudit", {
  con <- sections_con(list())
  skeleton <- section_skeleton(con, mini_lexicon())
  consistency <- order_consistency(con, skeleton)
  precedence <- section_precedence(con, skeleton)

  expect_equal(nrow(skeleton), 4L)
  expect_false(any(skeleton$v_kostre))
  expect_equal(consistency, list(posuzovano = 0, v_poradi = 0))
  expect_equal(nrow(precedence), 0L)
  expect_match(skeleton_text(skeleton, consistency), "nelze posoudit")
  expect_equal(nrow(skeleton_table(skeleton)), 4L)
})

test_that("skeleton_text skloňuje počet sekcí a jmenuje podíl pořadí", {
  one <- list(n1 = "a", n2 = "a")
  con <- sections_con(one)
  skeleton <- section_skeleton(con, mini_lexicon(c("a", "b")))
  text <- skeleton_text(skeleton, order_consistency(con, skeleton))
  expect_match(text, paste0("1", NBSP, "sekce"))
  expect_match(text, "nelze posoudit")

  con <- sections_con(ORDERED_NOTES)
  skeleton <- section_skeleton(con, mini_lexicon())
  text <- skeleton_text(skeleton, order_consistency(con, skeleton))
  expect_match(text, paste0("3", NBSP, "sekce"))
  expect_match(text, paste0("60,0", NBSP, "%"))
  expect_match(text, paste0("5", NBSP, "zpráv"))

  five <- paste0("s", 1:5)
  notes <- setNames(list(five, five), c("n1", "n2"))
  con <- sections_con(notes)
  skeleton <- section_skeleton(con, mini_lexicon(five))
  expect_match(skeleton_text(skeleton, order_consistency(con, skeleton)), paste0("5", NBSP, "sekcí"))
})

test_that("skeleton_text jmenuje prázdnou kostru, když žádná sekce nedosáhne pokrytí", {
  notes <- list(n1 = "a", n2 = "b", n3 = "c")
  con <- sections_con(notes)
  skeleton <- section_skeleton(con, mini_lexicon(c("a", "b", "c")))

  expect_match(skeleton_text(skeleton, order_consistency(con, skeleton)), "prázdná")
})

test_that("grafy kostry: osy v pořadí kostry, dlaždice NA je bílá, prázdná tabulka také projde", {
  disjoint <- list(
    n1 = c("a", "b"), n2 = c("a", "b"), n3 = c("a", "b"),
    n4 = c("d", "b"), n5 = c("d", "b"), n6 = c("d", "b")
  )
  con <- sections_con(disjoint)
  skeleton <- section_skeleton(con, mini_lexicon())
  order <- toupper(skeleton$sekce[skeleton$v_kostre])
  expect_equal(length(order), 3L)

  precedence <- section_precedence(con, skeleton)
  built <- ggplot2::ggplot_build(precedence_plot(precedence, skeleton))
  scale_x <- built$layout$panel_scales_x[[1]]
  scale_y <- built$layout$panel_scales_y[[1]]
  expect_equal(scale_x$get_limits(), order)
  expect_equal(scale_y$get_limits(), rev(order))
  no_common <- precedence$podil[is.na(precedence$podil)]
  expect_gt(length(no_common), 0L)
  expect_true("white" %in% built$data[[1]]$fill)

  points <- ggplot2::ggplot_build(skeleton_plot(skeleton))
  expect_equal(points$layout$panel_scales_y[[1]]$get_limits(), rev(order))

  empty <- sections_con(list())
  skeleton <- section_skeleton(empty, mini_lexicon())
  expect_no_error(ggplot2::ggplot_build(skeleton_plot(skeleton)))
  expect_no_error(ggplot2::ggplot_build(precedence_plot(section_precedence(empty, skeleton), skeleton)))
})

test_that("skeleton_table projde export_table s rozvržením sešitu, i nad prázdnou tabulkou", {
  for (notes in list(ORDERED_NOTES, list())) {
    con <- sections_con(notes)
    table <- skeleton_table(section_skeleton(con, mini_lexicon()))
    dir <- withr::local_tempdir()
    export_table(
      table,
      col.names = c("Sekce", "Popisek", "V kostře", "Pokrytí (%)", "Medián pozice", "IQR pozice"),
      align = "llcrrr",
      code = "sekce",
      label = "tbl-kostra",
      widths = list(24, 30, 10, 12, 12, 12),
      dir = dir
    )

    expect_true(file.exists(file.path(dir, "tbl-kostra.tex")))
  }
})

DIAGNOSTIC <- "diagnosis"
STRIP_KEYS <- c("a", "b", DIAGNOSTIC)
strip_lexicon <- function(diagnostic = DIAGNOSTIC) mini_lexicon(STRIP_KEYS, diagnostic)
LENGTH_ROWS <- data.frame(
  note_id = c("n1", "n1", "n1", "n2", "n2", "n3", "n3", "n3", "n4", "n5", "n6"),
  section = c(
    OTHER, "a", DIAGNOSTIC, "a", "b", "a", DIAGNOSTIC, "b", OTHER, OTHER, "b"
  ),
  span_chars = c(20, 30, 50, 40, 60, 10, 10, 80, 100, 300, 200),
  body_chars = c(10, 20, 40, 30, 50, 5, 5, 60, 90, 250, 100),
  stringsAsFactors = FALSE
)

lengths_con <- function(rows = LENGTH_ROWS, env = parent.frame()) {
  con <- mimic_con(env = env)
  rows$position <- as.integer(ave(seq_along(rows$note_id), rows$note_id, FUN = seq_along) - 1L)
  rows[c("span_chars", "body_chars")] <- lapply(rows[c("span_chars", "body_chars")], as.integer)
  if (is.null(rows$body_masked)) rows$body_masked <- FALSE
  DBI::dbWriteTable(con, SECTIONS_TABLE, rows, temporary = TRUE, overwrite = TRUE)
  con
}

test_that("sections_per_note: rozdělení včetně nuly a percentily", {
  con <- lengths_con()
  counts <- sections_per_note(con, strip_lexicon())

  expect_equal(counts$pocet, 0:3)
  expect_equal(counts$n, c(2, 1, 2, 1))
  expect_equal(unique(counts$celkem), 6)
  expect_equal(
    section_count_percentiles(con, strip_lexicon()),
    c(p10 = 0, p50 = 1, p75 = 2, p95 = 3, maximum = 3)
  )
})

test_that("sections_per_note nad prázdnou tabulkou dá nuly a percentily NA", {
  empty <- sections_con(list())
  counts <- sections_per_note(empty, strip_lexicon())

  expect_equal(counts$pocet, 0:3)
  expect_equal(counts$n, rep(0, 4))
  expect_true(all(is.na(section_count_percentiles(empty, strip_lexicon()))))
  expect_match(sections_per_note_text(counts, NULL), "nelze posoudit")
})

test_that("sections_per_note_text jmenuje percentily a zprávy bez sekce", {
  con <- lengths_con()
  counts <- sections_per_note(con, strip_lexicon())
  text <- sections_per_note_text(counts, section_count_percentiles(con, strip_lexicon()))

  expect_match(text, "medián 1")
  expect_match(text, "p95 3")
  expect_match(text, paste0("2", NBSP, "zprávy"))
})

test_that("body_lengths: medián, p75 a p95 těl po sekcích v pořadí kostry a řádek other", {
  con <- lengths_con()
  lexicon <- strip_lexicon()
  skeleton <- section_skeleton(con, lexicon)
  lengths <- body_lengths(con, skeleton, OTHER)

  expect_equal(lengths$sekce, c("a", "b", DIAGNOSTIC, OTHER))
  expect_equal(lengths$n, c(3, 3, 2, 3))
  expect_equal(lengths$p50, c(20, 60, 5, 90))
  expect_equal(lengths$p75, c(30, 100, 40, 250))
  expect_equal(lengths$p95, c(30, 100, 40, 250))
})

test_that("body_lengths nad prázdnou tabulkou dá řádky s nulou a NA", {
  con <- sections_con(list())
  lengths <- body_lengths(con, section_skeleton(con, strip_lexicon()), OTHER)

  expect_equal(nrow(lengths), 4L)
  expect_equal(lengths$n, rep(0, 4))
  expect_true(all(is.na(lengths$p50)))
  expect_equal(nrow(body_length_table(lengths)), 4L)
})

test_that("strip_share: počet a podíl zpráv, podíl textu ze span_chars a medián podílu", {
  strip <- strip_share(lengths_con(), strip_lexicon())

  expect_equal(strip$celkem, 6)
  expect_equal(strip$se_sekci, 2)
  expect_equal(strip$text_sekce, 60)
  expect_equal(strip$text_celkem, 900)
  expect_equal(strip$median_podilu, 0.3)
})

test_that("strip_share sečte všechny sekce označené v lexikonu", {
  strip <- strip_share(lengths_con(), strip_lexicon(c(DIAGNOSTIC, "b")))

  expect_equal(strip$sekce, c("b", DIAGNOSTIC))
  expect_equal(strip$se_sekci, 4)
  expect_equal(strip$text_sekce, 60 + 60 + 80 + 200)
})

test_that("strip_share zastaví render, když lexikon nemá diagnostickou sekci", {
  expect_error(strip_share(lengths_con(), strip_lexicon(character())), "diagnostickou", fixed = TRUE)
})

test_that("strip_share nad prázdnou tabulkou a bez zprávy se sekcí neshodí věta", {
  empty <- strip_share(sections_con(list()), strip_lexicon())
  expect_match(strip_share_text(empty), "nelze posoudit")

  none <- strip_share(sections_con(list(n1 = "a", n2 = "b")), strip_lexicon())
  expect_equal(none$se_sekci, 0)
  expect_true(is.na(none$median_podilu))
  expect_match(strip_share_text(none), paste0("0", NBSP, "zpráv"))
})

test_that("strip_share_text jmenuje sekci v jednotném a sekce ve množném čísle", {
  one <- strip_share_text(strip_share(lengths_con(), strip_lexicon()))
  two <- strip_share_text(strip_share(lengths_con(), strip_lexicon(c(DIAGNOSTIC, "b"))))

  expect_match(one, paste0("sekci `", DIAGNOSTIC, "`"), fixed = TRUE)
  expect_match(two, paste0("sekce `b` a `", DIAGNOSTIC, "`"), fixed = TRUE)
})

test_that("strip_share_text bez zprávy se sekcí jmenuje sekce ve správném čísle", {
  notes <- sections_con(list(n1 = "a", n2 = "a"))
  one <- strip_share_text(strip_share(notes, strip_lexicon()))
  two <- strip_share_text(strip_share(notes, strip_lexicon(c(DIAGNOSTIC, "b"))))

  expect_match(one, paste0("diagnostickou sekci `", DIAGNOSTIC, "`"), fixed = TRUE)
  expect_match(two, paste0("diagnostické sekce `b` a `", DIAGNOSTIC, "`"), fixed = TRUE)
})

test_that("strip_share počítá sekci se dvěma řádky synonym jednou", {
  lexicon <- strip_lexicon()
  lexicon$sections <- rbind(lexicon$sections, lexicon$sections[lexicon$sections$sekce == DIAGNOSTIC, ])
  strip <- strip_share(lengths_con(), lexicon)

  expect_equal(strip$sekce, DIAGNOSTIC)
  expect_match(strip_share_text(strip), paste0("odstraní sekci `", DIAGNOSTIC, "`"), fixed = TRUE)
})

test_that("strip_share_text jmenuje podíl zpráv a textu", {
  text <- strip_share_text(strip_share(lengths_con(), strip_lexicon()))

  expect_match(text, paste0("2", NBSP, "zprávy"))
  expect_match(text, paste0("6,7", NBSP, "%"))
  expect_match(text, paste0("30,0", NBSP, "%"))
})

test_that("headerless_notes: skupiny, počty, medián a p95 délky", {
  out <- headerless_notes(lengths_con(), OTHER)

  expect_equal(out$skupina, c("bez_nadpisu", "se_sekcemi"))
  expect_equal(out$n, c(2, 4))
  expect_equal(out$celkem, c(6, 6))
  expect_equal(out$p50, c(100, 100))
  expect_equal(out$p95, c(300, 200))
})

test_that("headerless_histogram: podíly se v každé skupině sečtou na 1", {
  hist <- headerless_histogram(lengths_con(), OTHER)
  shares <- histogram_shares(hist, "skupina")

  expect_setequal(unique(hist$skupina), c("bez_nadpisu", "se_sekcemi"))
  expect_equal(tapply(shares$podil, shares$skupina, sum)[["bez_nadpisu"]], 1)
  expect_equal(tapply(shares$podil, shares$skupina, sum)[["se_sekcemi"]], 1)
})

test_that("headerless nad prázdnou tabulkou: nuly, prázdný histogram, věta nelze posoudit", {
  con <- sections_con(list())
  out <- headerless_notes(con, OTHER)

  expect_equal(out$n, c(0, 0))
  expect_true(all(is.na(out$p50)))
  expect_equal(nrow(headerless_histogram(con, OTHER)), 0L)
  expect_match(headerless_text(out), "nelze posoudit")
  expect_equal(nrow(headerless_table(out)), 2L)
  expect_no_error(ggplot2::ggplot_build(headerless_plot(headerless_histogram(con, OTHER))))
})

test_that("headerless_text skloňuje počty a jmenuje délky skupin", {
  text <- headerless_text(headerless_notes(lengths_con(), OTHER))

  expect_match(text, paste0("2", NBSP, "zprávy"))
  expect_match(text, paste0("33,3", NBSP, "%"))
  expect_match(text, paste0("100", NBSP, "znaků"))

  all_sections <- headerless_notes(sections_con(list(n1 = "a")), OTHER)
  expect_match(headerless_text(all_sections), "Každá zpráva")
  five <- headerless_notes(sections_con(setNames(rep(list(OTHER), 5), paste0("n", 1:5))), OTHER)
  expect_match(headerless_text(five), paste0("5", NBSP, "zpráv"))
})

test_that("grafy počtu sekcí a zpráv bez nadpisů projdou ggplot_build s daty i bez nich", {
  con <- lengths_con()
  counts <- sections_per_note(con, strip_lexicon())
  built <- ggplot2::ggplot_build(sections_per_note_plot(counts))
  expect_equal(built$layout$panel_scales_x[[1]]$get_limits(), as.character(0:3))
  expect_equal(sum(built$data[[1]]$y), 1)

  hist <- headerless_histogram(con, OTHER)
  expect_gt(nrow(ggplot2::ggplot_build(headerless_plot(hist))$data[[1]]), 0L)

  empty <- sections_con(list())
  empty_counts <- sections_per_note(empty, strip_lexicon())
  expect_no_error(ggplot2::ggplot_build(sections_per_note_plot(empty_counts)))
})

export_layout <- function(table, label, dir, code = character()) {
  layout <- TABLE_LAYOUTS[[label]]
  export_table(
    table, col.names = layout$col.names, align = layout$align, widths = layout$widths,
    code = code, label = label, dir = dir
  )
}

test_that("tabulky kapitoly projdou export_table s rozvržením sešitu, i nad prázdnou tabulkou", {
  for (rows in list(LENGTH_ROWS, NULL)) {
    con <- if (is.null(rows)) sections_con(list()) else lengths_con(rows)
    skeleton <- section_skeleton(con, strip_lexicon())
    dir <- withr::local_tempdir()
    export_layout(skeleton_table(skeleton), "tbl-kostra", dir, "sekce")
    export_layout(body_length_table(body_lengths(con, skeleton, OTHER)), "tbl-delky", dir, "sekce")
    export_layout(headerless_table(headerless_notes(con, OTHER)), "tbl-bez-nadpisu", dir)

    expect_true(all(file.exists(file.path(dir, paste0(names(TABLE_LAYOUTS), ".tex")))))
  }
})

test_that("šířky v TABLE_LAYOUTS odpovídají tbl-colwidths chunků sešitu", {
  notebook <- readLines("../../9-text-structure.qmd", encoding = "UTF-8")
  layouts <- c(TABLE_LAYOUTS, NGRAM_LAYOUTS, BHC_LAYOUTS, PREPROCESSING_LAYOUTS)
  for (label in names(layouts)) {
    start <- which(notebook == paste("#| label:", label))
    expect_length(start, 1L)
    line <- notebook[start + grep("^#\\| tbl-colwidths:", notebook[start + 1:3])[[1]]]
    widths <- as.numeric(strsplit(gsub("[^0-9,]", "", line), ",")[[1]])

    expect_equal(widths, layouts[[label]]$widths)
  }
})

test_that("body_length_text jmenuje nejdelší a nejkratší tělo v mediánu a text mimo sekce", {
  con <- lengths_con()
  skeleton <- section_skeleton(con, strip_lexicon())
  text <- body_length_text(body_lengths(con, skeleton, OTHER), OTHER)

  expect_match(text, paste0("`b` (60", NBSP, "znaků)"), fixed = TRUE)
  expect_match(text, paste0("`", DIAGNOSTIC, "` (5", NBSP, "znaků)"), fixed = TRUE)
  expect_match(text, paste0("medián 90", NBSP, "znaků"))
})

test_that("body_length_text skloňuje jeden znak a nad prázdnou tabulkou nelze posoudit", {
  one <- lengths_con(data.frame(
    note_id = "n1", section = "a", span_chars = 10, body_chars = 1, stringsAsFactors = FALSE
  ))
  text <- body_length_text(body_lengths(one, section_skeleton(one, strip_lexicon()), OTHER), OTHER)
  expect_match(text, paste0("1", NBSP, "znak"))

  empty <- sections_con(list())
  lengths <- body_lengths(empty, section_skeleton(empty, strip_lexicon()), OTHER)
  expect_match(body_length_text(lengths, OTHER), "nelze posoudit")
})

MASKED_ROWS <- data.frame(
  note_id = c("n1", "n1", "n2", "n2", "n3", "n3"),
  section = c("a", "b", "a", "b", "a", "b"),
  span_chars = c(30, 20, 40, 20, 50, 20),
  body_chars = c(20, 3, 30, 3, 40, 12),
  body_masked = c(FALSE, TRUE, FALSE, TRUE, FALSE, FALSE),
  stringsAsFactors = FALSE
)

test_that("body_lengths spočítá těla, která jsou jen maska, a tabulka ukáže jejich podíl", {
  con <- lengths_con(MASKED_ROWS)
  lengths <- body_lengths(con, section_skeleton(con, strip_lexicon()), OTHER)
  row <- function(key) lengths[lengths$sekce == key, ]

  expect_equal(c(row("a")$maskovano, row("b")$maskovano), c(0, 2))
  table <- body_length_table(lengths)
  expect_equal(table$maskovano[table$sekce == "b"], "66,7")
  expect_equal(table$maskovano[table$sekce == "a"], "0,0")
})

test_that("body_length_text vynechá sekci, jejíž tělo je většinou maska, a jmenuje ji zvlášť", {
  con <- lengths_con(MASKED_ROWS)
  text <- body_length_text(body_lengths(con, section_skeleton(con, strip_lexicon()), OTHER), OTHER)

  expect_match(text, "nejkratší sekce `a`", fixed = TRUE)
  expect_match(text, "Tělo sekce `b` je u", fixed = TRUE)
  expect_match(text, "jen maska `___`", fixed = TRUE)
})

test_that("body_lengths rozliší medián, p75 a p95 na dvaceti různých délkách", {
  rows <- data.frame(
    note_id = sprintf("n%02d", 1:20), section = "a", span_chars = 100, body_chars = 1:20,
    stringsAsFactors = FALSE
  )
  con <- lengths_con(rows)
  lengths <- body_lengths(con, section_skeleton(con, strip_lexicon()), OTHER)
  row <- lengths[lengths$sekce == "a", ]

  expect_equal(c(row$p50, row$p75, row$p95), c(10, 15, 19))
})

test_that("body_lengths sečte části other jedné zprávy, řádek other počítá zprávy", {
  rows <- data.frame(
    note_id = c("n1", "n1", "n1", "n1", "n2", "n2"),
    section = c(OTHER, "a", OTHER, "b", OTHER, "a"),
    span_chars = c(40, 20, 20, 20, 50, 20),
    body_chars = c(30, 10, 15, 10, 45, 10),
    body_masked = c(FALSE, FALSE, TRUE, FALSE, TRUE, FALSE),
    stringsAsFactors = FALSE
  )
  con <- lengths_con(rows)
  lengths <- body_lengths(con, section_skeleton(con, strip_lexicon()), OTHER)
  row <- lengths[lengths$sekce == OTHER, ]

  expect_equal(c(row$n, row$p50, row$p95, row$maskovano), c(2, 45, 45, 1))
})

test_that("skeleton_order rozhodne shodu mediánu i pokrytí pořadím lexikonu při obráceném vstupu", {
  frame <- data.frame(
    sekce = c("c", "b", "a"), v_kostre = TRUE, median = 1, n = 5, poradi = c(3, 2, 1)
  )

  expect_equal(frame$sekce[skeleton_order(frame)], c("a", "b", "c"))
})

RESIDUE_TEXTS <- c(
  # druhá hlavička v těle jiné sekce
  "Allergies:\nnone\n\nDischarge Diagnosis:\nA\n\nDischarge Condition:\nOK\nDischarge Diagnoses:\nB\n",
  # druhý výskyt uvnitř těla diagnostické sekce odstraní strip spolu s ní
  "Discharge Diagnosis:\nA\nDischarge Diagnoses:\nB\n",
  # bez diagnostické sekce
  "Allergies:\nnone\n",
  # hlavička uprostřed řádku za hlavičkou části není hlavička
  "Allergies: Discharge Diagnosis: x\n\nDischarge Diagnosis:\nA\n",
  # několik zbytkových hlaviček ve dvou ponechaných částech se počítá jednou
  "Discharge Diagnosis:\nA\n\nAllergies:\nDischarge Diagnoses: x\n\nSocial History:\nDischarge Diagnosis: y\n"
)

residue_con <- function(texts, env = parent.frame()) {
  con <- corpus_con(texts, env = env)
  fixture_segments(con)
  con
}

REAL_LEXICON <- function() read_section_headers(section_headers_path())

test_that("strip_residue: zbytek je druhá hlavička v ponechané části, jmenovatel je se_sekci", {
  residue <- strip_residue(residue_con(RESIDUE_TEXTS), REAL_LEXICON())

  expect_equal(residue$se_sekci, 4)
  expect_equal(residue$zbytek, 2)
})

test_that("strip_residue nehledá zbytek ve zprávě bez diagnostické sekce", {
  text <- "Discharge Diagnosis:\nx\n"
  con <- corpus_con(text)
  sections_of(con, list(c(other = text)))
  residue <- strip_residue(con, REAL_LEXICON())

  expect_equal(residue$zbytek, 0)
  expect_equal(residue$se_sekci, 0)
})

test_that("strip_residue počítá zprávu jednou, i když má víc zbytkových hlaviček", {
  residue <- strip_residue(residue_con(RESIDUE_TEXTS[[5]]), REAL_LEXICON())

  expect_equal(residue$se_sekci, 1)
  expect_equal(residue$zbytek, 1)
})

test_that("strip_residue: hlavička uprostřed řádku za hlavičkou části není zbytek", {
  residue <- strip_residue(residue_con(RESIDUE_TEXTS[[4]]), REAL_LEXICON())

  expect_equal(residue$se_sekci, 1)
  expect_equal(residue$zbytek, 0)
})

test_that("strip_residue zastaví render, když lexikon nemá diagnostickou sekci", {
  lexicon <- REAL_LEXICON()
  lexicon$sections$diagnostic <- FALSE

  expect_error(strip_residue(residue_con(RESIDUE_TEXTS), lexicon), "diagnostickou", fixed = TRUE)
})

test_that("strip_residue nad prázdnou tabulkou a bez diagnostické sekce: nuly a nelze posoudit", {
  con <- mimic_con()
  fixture_segments(con)
  empty <- strip_residue(con, REAL_LEXICON())
  none <- strip_residue(residue_con(RESIDUE_TEXTS[[3]]), REAL_LEXICON())

  expect_equal(c(empty$se_sekci, empty$zbytek), c(0, 0))
  expect_equal(c(none$se_sekci, none$zbytek), c(0, 0))
  expect_match(strip_residue_text(empty), "nelze posoudit")
  expect_match(strip_residue_text(none), "nelze posoudit")
})

test_that("strip_residue_text jmenuje počet, podíl a rozdíl proti sloupci opakování", {
  text <- strip_residue_text(strip_residue(residue_con(RESIDUE_TEXTS), REAL_LEXICON()))

  expect_match(text, paste0("2", NBSP, "zprávy"))
  expect_match(text, paste0("50,0", NBSP, "%"))
  expect_match(text, paste0("(2", NBSP, "zprávy z 4)"), fixed = TRUE)
  expect_match(text, "opakování", fixed = TRUE)
})

test_that("strip_residue_text skloňuje počty: 1 zpráva, 2 zprávy, 5 zpráv", {
  one <- strip_residue_text(list(se_sekci = 1, zbytek = 1))
  expect_match(one, paste0("(1", NBSP, "zpráva z 1)"), fixed = TRUE)

  two <- strip_residue_text(list(se_sekci = 2, zbytek = 2))
  expect_match(two, paste0("(2", NBSP, "zprávy z 2)"), fixed = TRUE)

  five <- strip_residue_text(list(se_sekci = 5, zbytek = 5))
  expect_match(five, paste0("(5", NBSP, "zpráv z 5)"), fixed = TRUE)
})

test_that("strip_residue_text se zprávou s diagnostickou sekcí a bez zbytku uvede nulu", {
  residue <- strip_residue(residue_con(RESIDUE_TEXTS[[2]]), REAL_LEXICON())
  text <- strip_residue_text(residue)

  expect_equal(c(residue$se_sekci, residue$zbytek), c(1, 0))
  expect_match(text, paste0("(0", NBSP, "zpráv z "), fixed = TRUE)
  expect_no_match(text, "nelze posoudit")
})

test_that("header_text_sql vrátí přesně hlavičku části včetně odsazení a dvojtečky", {
  text <- "  Allergies:\nnone\n\n\tChief Complaint: pain\n"
  con <- corpus_con(text)
  fixture_segments(con)

  out <- DBI::dbGetQuery(con, sprintf("
    SELECT s.section, %s AS header, %s AS part
    FROM %s s JOIN discharge d ON d.note_id = s.note_id ORDER BY s.position
  ", header_text_sql(), part_text_sql(), SECTIONS_TABLE))

  expect_equal(out$section, c(OTHER, "allergies", "chief_complaint"))
  expect_equal(out$header, c("", "  Allergies:", "\tChief Complaint:"))
  expect_equal(out$part[2:3], c("  Allergies:\nnone\n\n", "\tChief Complaint: pain\n"))
})

test_that("header_text_sql je prefix part_text_sql a zbytek je tělo části", {
  text <- "Allergies:\nžluť\n\nChief Complaint:\npain\n"
  con <- corpus_con(text)
  fixture_segments(con)

  out <- DBI::dbGetQuery(con, sprintf("
    SELECT %s AS header, %s AS part, substring(d.text, s.body_start + 1, s.body_end - s.body_start) AS body
    FROM %s s JOIN discharge d ON d.note_id = s.note_id ORDER BY s.position
  ", header_text_sql(), part_text_sql(), SECTIONS_TABLE))

  expect_equal(paste0(out$header, out$body), out$part)
})


test_that("texts_without_sections vyřízne vyřazené oddíly a zachová ostatní text", {
  chief <- "Chief Complaint:\npain\n"
  allergies <- "Allergies:\nheparin\n\n"
  con <- corpus_con(c(paste0(allergies, chief), chief))
  sections_of(con, list(c(other = "", allergies = allergies, chief_complaint = chief),
    c(other = "", chief_complaint = chief)))
  table <- texts_without_sections(con, "allergies", "t")
  out <- DBI::dbGetQuery(con, paste("SELECT * FROM", table, "ORDER BY note_id"))
  expect_equal(out$text, paste0(corpus_padding(c("h1", "h2")), chief))
})

test_that("texts_without_sections ponechá zprávu, jejíž všechny části jsou vyřazené, s prázdným textem", {
  allergies <- "Allergies:\nheparin\n"
  chief <- "Chief Complaint:\npain\n"
  con <- corpus_con(c(allergies, chief))
  sections_of(con, list(c(other = "", allergies = allergies), c(other = "", chief_complaint = chief)))
  table <- texts_without_sections(con, c("other", "allergies"), "t")
  out <- DBI::dbGetQuery(con, paste("SELECT * FROM", table, "ORDER BY note_id"))
  expect_equal(nrow(out), 2L)
  expect_equal(out$text, c("", chief))
})

test_that("texts_without_sections nad offsety parseru vyřízne Allergies", {
  con <- corpus_con("Allergies:\nžluť\n\nChief Complaint:\npain\n")
  fixture_segments(con)
  kept <- c(allergies = "Chief Complaint:\npain\n", chief_complaint = "Allergies:\nžluť\n\n")
  for (section in names(kept)) {
    table <- texts_without_sections(con, section, "t")
    expect_equal(DBI::dbGetQuery(con, paste("SELECT text FROM", table))$text,
      paste0(corpus_padding("h1"), kept[[section]]))
  }
})

test_that("texts_without_sections zachová všechny zprávy i s malým limitem paměti", {
  con <- DBI::dbConnect(duckdb::duckdb())
  withr::defer(DBI::dbDisconnect(con, shutdown = TRUE))
  directory <- withr::local_tempdir()
  DBI::dbExecute(con, sprintf("SET temp_directory = %s", DBI::dbQuoteString(con, directory)))
  DBI::dbExecute(con, "SET threads = 1")
  DBI::dbExecute(con, "SET memory_limit = '128MB'")
  DBI::dbExecute(con, "
    CREATE TEMP TABLE discharge AS
    SELECT i::VARCHAR AS note_id, repeat(lpad(i::VARCHAR, 8, '0') || chr(10), 1000) AS text
    FROM range(10000) t(i)")
  DBI::dbExecute(con, sprintf("
    CREATE TEMP TABLE %s AS
    SELECT note_id, p::INTEGER AS position, 'other' AS section,
      1500::INTEGER AS span_chars, ((p + 1) * 1500)::INTEGER AS body_end
    FROM discharge CROSS JOIN range(6) t(p)", SECTIONS_TABLE))

  table <- texts_without_sections(con, "allergies", "memory_texts")

  out <- DBI::dbGetQuery(con, sprintf("
    SELECT count(*) AS n, count(DISTINCT note_id) AS unique_notes,
      count(*) FILTER (WHERE text = repeat(lpad(note_id, 8, '0') || chr(10), 1000)) AS unchanged,
      sum(length(text)) AS chars FROM %s", table))
  expect_equal(as.numeric(out[1, ]), c(10000, 10000, 10000, 90000000))
})
