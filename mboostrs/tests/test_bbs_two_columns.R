# bbs(a, b) is the tensor-product P-spline surface that bspatial(a, b) builds,
# with bspatial's 6-df default. The parser read the first column only, so the
# second was dropped silently. With an explicit df it matches mboost's bbs(a, b).
suppressMessages(library(mboostrs))
set.seed(1); n <- 300
d <- data.frame(a = runif(n), b = runif(n))
d$y <- sin(3 * d$a) * d$b + rnorm(n, sd = 0.1)
nd <- d[c(10:20, 200:210), ]
ctrl <- mboostrs::boost_control(mstop = 50)
via_bbs <- mboostrs::gamboost(y ~ bbs(a, b, df = 8), data = d, control = ctrl)
via_bspatial <- mboostrs::gamboost(y ~ bspatial(a, b, df = 8), data = d, control = ctrl)
gap <- max(abs(via_bbs$fitted - via_bspatial$fitted),
           abs(predict(via_bbs, newdata = nd) - predict(via_bspatial, newdata = nd)))
if (gap > 0) stop("bbs(a, b) differs from bspatial(a, b): ", gap)
default_bbs <- mboostrs::gamboost(y ~ bbs(a, b), data = d, control = ctrl)
default_bspatial <- mboostrs::gamboost(y ~ bspatial(a, b), data = d, control = ctrl)
if (max(abs(default_bbs$fitted - default_bspatial$fitted)) > 0) stop("bbs(a, b) must default to 6 df")
refused <- function(f, pattern) {
  message <- tryCatch({mboostrs::gamboost(f, data = d, control = ctrl); ""},
                      error = function(e) conditionMessage(e))
  if (!grepl(pattern, message, fixed = TRUE)) stop(deparse(f), " was not refused: ", message)
}
d$c <- runif(n)
refused(y ~ bbs(a, b, c), "names 3 columns")
refused(y ~ bbs(a, b, cyclic = TRUE), "cyclic= applies to one-column bbs only")
if (requireNamespace("mboost", quietly = TRUE)) {
  suppressMessages(library(mboost))
  up <- mboost::gamboost(y ~ bbs(a, b, df = 8), data = d, control = mboost::boost_control(mstop = 50))
  gap <- max(abs(fitted(up) - via_bbs$fitted), abs(predict(up, newdata = nd) - predict(via_bbs, newdata = nd)))
  if (gap > 1e-6) stop("bbs(a, b, df = 8) differs from mboost: ", gap)
}
cat("test_bbs_two_columns.R: ok\n")
