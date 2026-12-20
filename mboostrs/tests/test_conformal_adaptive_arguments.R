# decay and time are read only by method = "adaptive" (#126); an explicit
# decay, 0.99 included, is used as given, and NULL chooses it from the scores.
suppressMessages(library(mboostrs))
ns <- asNamespace("mboostrs")

set.seed(3)
n <- 400
x <- runif(n)
d <- data.frame(y = 1 + x + rnorm(n, sd = ifelse(seq_len(n) > 300, 3, 1)), x = x)
fit <- glmboost(y ~ x, data = d, family = Gaussian())

for (args in list(list(decay = 0.9), list(time = "x"), list(decay = 0.99))) {
  err <- tryCatch(do.call(conformal_interval, c(list(fit, method = "split"), args)),
                  error = function(e) conditionMessage(e))
  stopifnot(is.character(err), grepl("read only by method = \"adaptive\"", err, fixed = TRUE))
}

err <- tryCatch(conformal_interval(fit, method = "adaptive", decay = 1.5),
                error = function(e) conditionMessage(e))
stopifnot(grepl("decay must be a finite number in (0, 1]", err, fixed = TRUE))

scores <- abs(rnorm(200)) * c(rep(1, 100), rep(3, 100))
stopifnot(identical(ns$.adaptive_gamma_r(scores, 0.99), 0.99))
stopifnot(ns$.adaptive_gamma_r(scores, NULL) != 0.99)
stopifnot(identical(ns$.adaptive_gamma_r(scores, 0.5), 0.5))
