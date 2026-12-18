library(mboostrs)
set.seed(016)
n <- 150L
x <- seq(-1, 1, length.out = n)
g <- rep(seq_len(6), each = 25)
data <- data.frame(x = x, z = rnorm(n), g = factor(g), duplicate = 3 * x)
data$y <- 1 + 2*x + 0.25*data$z + rnorm(n, sd = .2)
audit <- explore_table(data, seed = 7L)
stopifnot("x" %in% unlist(audit$one_column_keys),
          "g" %in% unlist(audit$group_codes),
          length(audit$predictability) == ncol(data),
          any(vapply(audit$replicated_associations,
                     function(row) setequal(unlist(row$columns), c("x", "duplicate")), FALSE)))

fit <- gamboost(y ~ bols(x) + bols(z), data, control = boost_control(mstop = 30))
curve <- accumulated_local_effect(fit, data, "x", bins = 5)
stopifnot(abs(mean(curve$observation_effect)) < 1e-12,
          all(diff(curve$effect) > 0), sum(curve$counts) == nrow(data))

graph <- list(directed = list(c("z", "x"), c("z", "y"), c("x", "y")))
search <- graph_search(data[, c("x", "z", "y")], "y", graph,
                       exposure = "x", folds = 3L, mstop = 25L)
stopifnot(length(search$folds) == 3L, setequal(search$graph_only, c("x", "z")))
for (fold in search$folds) {
  stopifnot(length(intersect(fold$training_rows, fold$assessment_rows)) == 0L,
            identical(unlist(fold$graph$adjustment_sets[[1L]]), "z"))
}

model <- list(mu = y ~ bmono(x, constraint = "increasing_concave", knots = 8) + bols(z),
              sigma = y ~ bols(z))
result <- check_declarations(model, data, mstop = 35L, folds = 3L, bins = 5L,
                             contrast = c(-.5, .5))
stopifnot(length(result) == 1L,
          result[[1L]]$enforcement == "exact on the fitted spline",
          result[[1L]]$parameter == "mu", length(result[[1L]]$fold_scores) == 3L,
          is.finite(result[[1L]]$contrast))

double <- double_model(y ~ bols(x) + bols(z), y ~ bols(x), data, folds = 3L, mstop = 30L)
distribution <- predict(double, data)
stopifnot(length(distribution$mu) == n, all(is.finite(distribution$mu)),
          all(distribution$sigma > 0), length(double$spread_rows) == n,
          length(double$rounds) >= 2L,
          abs(mean(double$location_weights) - 1) < 1e-12)

q <- quantile_boost(y ~ bols(x), data, quantiles = c(.25, .75), folds = 3L, max_mstop = 30L)
qhat <- predict(q, data)
stopifnot(nrow(qhat) == n, ncol(qhat) == 2L, all(is.finite(qhat)), all(qhat[, 1] <= qhat[, 2]))
