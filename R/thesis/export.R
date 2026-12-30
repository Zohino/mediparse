THESIS_WIDTH_CM <- 16.5
THESIS_FONT <- "Libertinus Serif"
THESIS_FONT_SIZE <- 10

PALETTE_CATEGORICAL <- unname(grDevices::palette.colors(palette = "Okabe-Ito")[c(6, 2, 1, 5, 7)])
SEQUENTIAL_BEGIN <- 0.45

LABEL_PATTERN <- "^[a-z0-9-]+$"

LATEX_SPECIALS <- c(
  "\\" = "\\textbackslash{}",
  "&" = "\\&",
  "%" = "\\%",
  "$" = "\\$",
  "#" = "\\#",
  "_" = "\\_",
  "{" = "\\{",
  "}" = "\\}",
  "~" = "\\textasciitilde{}",
  "^" = "\\textasciicircum{}",
  "<" = "\\textless{}",
  ">" = "\\textgreater{}"
)

export_dir <- function(input = knitr::current_input()) {
  file.path("..", "results", "eda", tools::file_path_sans_ext(input))
}

latex_escape <- function(x) {
  vapply(
    as.character(x),
    function(value) {
      chars <- strsplit(value, "", fixed = TRUE)[[1]]
      known <- chars %in% names(LATEX_SPECIALS)
      chars[known] <- LATEX_SPECIALS[chars[known]]
      paste(chars, collapse = "")
    },
    character(1),
    USE.NAMES = FALSE
  )
}

check_label <- function(label) {
  if (!is.character(label) || length(label) != 1L || !grepl(LABEL_PATTERN, label)) {
    stop("Chunk potřebuje label odpovídající ", LABEL_PATTERN, " (název exportovaného souboru).")
  }
}

check_layout <- function(df, sides, widths) {
  if (length(sides) != ncol(df) || !all(sides %in% c("l", "c", "r"))) {
    stop("align musí mít jeden znak l, c nebo r na sloupec (", ncol(df), ").")
  }
  if (length(widths) == 0L) {
    return(invisible(NULL))
  }
  numbers <- suppressWarnings(as.numeric(unlist(widths)))
  if (length(numbers) != ncol(df) || !all(is.finite(numbers) & numbers > 0)) {
    stop("widths musí být kladná čísla, jedno na sloupec (", ncol(df), ").")
  }
}

text_cells <- function(df) {
  as.data.frame(
    lapply(df, function(column) if (is.character(column)) column else as.character(column)),
    stringsAsFactors = FALSE,
    check.names = FALSE
  )
}

column_spec <- function(align, widths) {
  if (length(widths) == 0L) {
    return(align)
  }
  mapply(
    function(side, width) {
      alignment <- switch(
        side,
        l = "\\raggedright",
        r = "\\raggedleft",
        c = "\\centering"
      )
      sprintf(
        ">{%s\\arraybackslash}p{\\dimexpr %s\\linewidth-2\\tabcolsep\\relax}",
        alignment, format(width / 100)
      )
    },
    align, as.numeric(unlist(widths)),
    USE.NAMES = FALSE
  )
}

latex_cells <- function(df, code) {
  out <- lapply(names(df), function(name) {
    cells <- latex_escape(df[[name]])
    if (!name %in% code) {
      return(cells)
    }
    sprintf("\\texttt{%s}", cells)
  })
  names(out) <- names(df)
  as.data.frame(out, stringsAsFactors = FALSE, check.names = FALSE)
}

markdown_cells <- function(df, code) {
  out <- df
  for (name in intersect(code, names(df))) {
    out[[name]] <- sprintf("`%s`", df[[name]])
  }
  out
}

export_table <- function(
    df, col.names, align, code = character(),
    label = knitr::opts_current$get("label"),
    widths = knitr::opts_current$get("tbl-colwidths"),
    dir = export_dir(), indent = TRUE) {
  check_label(label)
  sides <- strsplit(align, "", fixed = TRUE)[[1]]
  check_layout(df, sides, widths)
  df <- text_cells(df)
  tex <- knitr::kable(
    latex_cells(df, code),
    format = "latex",
    booktabs = TRUE,
    linesep = "",
    escape = FALSE,
    col.names = latex_escape(col.names),
    align = column_spec(sides, widths),
    row.names = FALSE
  )
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  # Tabulka přes celou sazbu by s odstavcovou zarážkou přesáhla její šířku.
  tex <- trimws(as.character(tex))
  if (!indent) {
    # Bez okamžitého ukončení odstavce přidá konec souboru mezeru za tabulkou.
    tex <- paste0("\\noindent\n", tex, "\\par")
  }
  writeLines(tex, file.path(dir, paste0(label, ".tex")), useBytes = TRUE)
  knitr::kable(markdown_cells(df, code), col.names = col.names, align = align, row.names = FALSE)
}

theme_thesis <- function() {
  ggplot2::theme_minimal(base_family = THESIS_FONT, base_size = THESIS_FONT_SIZE) +
    ggplot2::theme(
      geom = ggplot2::element_geom(fill = PALETTE_CATEGORICAL[[1]]),
      palette.fill.discrete = PALETTE_CATEGORICAL,
      palette.colour.discrete = PALETTE_CATEGORICAL
    )
}

scale_fill_sequential <- function(...) {
  ggplot2::scale_fill_viridis_c(..., begin = SEQUENTIAL_BEGIN, direction = -1, na.value = "white")
}

embedded_fonts <- function(path) {
  system2("pdffonts", shQuote(path), stdout = TRUE)
}

check_embedded_font <- function(path) {
  expected <- gsub(" ", "", THESIS_FONT, fixed = TRUE)
  if (any(grepl(expected, embedded_fonts(path), fixed = TRUE))) {
    return(invisible(path))
  }
  unlink(path)
  stop(
    "PDF grafu nevložilo písmo ", THESIS_FONT, ": cairo dosadilo jiné. ",
    "Nainstaluj písmo systémovým balíkem (Fedora: libertinus-fonts, ",
    "Debian: fonts-libertinus), jinde bash scripts/install-libertinus.sh."
  )
}

export_figure <- function(
    plot, height_cm,
    label = knitr::opts_current$get("label"),
    dir = export_dir()) {
  check_label(label)
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  path <- file.path(dir, paste0(label, ".pdf"))
  ggplot2::ggsave(
    path, plot,
    device = grDevices::cairo_pdf,
    width = THESIS_WIDTH_CM, height = height_cm, units = "cm"
  )
  check_embedded_font(path)
  plot
}

metric_text <- function(x) {
  out <- formatC(x, format = "f", digits = 3, decimal.mark = ",")
  out[is.na(x)] <- "–"
  out
}

significant_text <- function(x, digits = 3) {
  out <- formatC(x, digits = digits, format = "fg", flag = "#", decimal.mark = ",")
  out[is.na(x)] <- "–"
  out
}

signed_text <- function(x, render) {
  ifelse(is.na(x), "–", paste0(ifelse(x < 0, "−", "+"), render(abs(x))))
}

interval_text <- function(value, low, high, render) {
  paste0(render(value), " [", render(low), ";", NBSP, render(high), "]")
}

signed_axis_text <- function(x, render) {
  ifelse(x == 0, "0", signed_text(x, render))
}

percent_axis <- function(x) {
  paste0(format(100 * x, decimal.mark = ",", trim = TRUE), NBSP, "%")
}

export_json <- function(
    x,
    label = knitr::opts_current$get("label"),
    dir = export_dir()) {
  check_label(label)
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  path <- file.path(dir, paste0(label, ".json"))
  jsonlite::write_json(
    x, path,
    auto_unbox = TRUE, digits = NA, na = "null", pretty = TRUE
  )
  invisible(path)
}
