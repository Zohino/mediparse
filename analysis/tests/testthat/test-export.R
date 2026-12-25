test_that("měření se sází na tři platné číslice s desetinnou čárkou", {
  expect_identical(significant_text(c(0.0294, 0.8822, 0.0088, 30, 0.015, NA)),
                   c("0,0294", "0,882", "0,00880", "30,0", "0,0150", "–"))
})

test_that("tabulka přes celou sazbu může vypnout odstavcovou zarážku", {
  dir <- withr::local_tempdir()
  export_table(data.frame(Hodnota = "1"), col.names = "Hodnota", align = "r",
               label = "full-width", widths = 100, dir = dir, indent = FALSE)
  lines <- readLines(file.path(dir, "full-width.tex"), encoding = "UTF-8")
  expect_identical(lines[1], "\\noindent")
  expect_identical(tail(lines, 1), "\\end{tabular}\\par")
})


test_that("sdílené popisky drží znaménka, nulu osy a nezalomitelný interval", {
  expect_identical(signed_axis_text(c(-0.4, 0, 0.4), significant_text),
                   c("−0,400", "0", "+0,400"))
  expect_identical(interval_text(.155, .15, .16, significant_text), "0,155 [0,150; 0,160]")
  expect_identical(interval_text(.4, .3, .5, function(x) signed_text(x, significant_text)),
                   "+0,400 [+0,300; +0,500]")
})
