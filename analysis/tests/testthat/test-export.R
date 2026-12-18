test_that("měření se sází na tři platné číslice s desetinnou čárkou", {
  expect_identical(significant_text(c(0.0294, 0.8822, 0.0088, 30, 0.015, NA)),
                   c("0,0294", "0,882", "0,00880", "30,0", "0,0150", "–"))
})
