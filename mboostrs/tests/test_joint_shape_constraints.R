library(mboostrs)

set.seed(41)
n <- 160
dd <- data.frame(x=seq(0, 3, length.out=n), z=rnorm(n))
dd$y <- log1p(dd$x) + 0.08 * rnorm(n)
D <- diff(diag(12))
Cmat <- rbind(D, -diff(D))
named <- y ~ bmono(x, knots=8, constraint="increasing_concave")
matrix_term <- y ~ bconstrained(x, knots=8, C=Cmat)
ctrl <- boost_control(mstop=35, nu=0.1)

a <- gamboost(named, data=dd, control=ctrl)
b <- gamboost(matrix_term, data=dd, control=ctrl)
stopifnot(isTRUE(all.equal(as.numeric(predict(a, newdata=dd)),
                          as.numeric(predict(b, newdata=dd)), tolerance=1e-9)))

A <- gamboostLSS(list(mu=named, sigma=y ~ bols(z)), data=dd,
                families=GaussianLSS(), control=ctrl)
B <- gamboostLSS(list(mu=matrix_term, sigma=y ~ bols(z)), data=dd,
                families=GaussianLSS(), control=ctrl)
p <- predict(A, newdata=dd, type="response")
q <- predict(B, newdata=dd, type="response")
stopifnot(isTRUE(all.equal(p$mu,q$mu,tolerance=1e-9)),
          isTRUE(all.equal(p$sigma,q$sigma,tolerance=1e-9)))
at20 <- predict(A, newdata=dd, type="response", mstop=20L)
bt20 <- predict(B, newdata=dd, type="response", mstop=20L)
stopifnot(isTRUE(all.equal(at20,bt20,tolerance=1e-9)))
refitted <- gamboostLSS(list(mu=named, sigma=y ~ bols(z)), data=dd,
                       families=GaussianLSS(), control=ctrl)
stopifnot(isTRUE(all.equal(p,predict(refitted, newdata=dd, type="response"),tolerance=1e-9)))
path <- tempfile(fileext=".rds")
saveRDS(A, path)
restored <- predict(readRDS(path), newdata=dd, type="response")
stopifnot(isTRUE(all.equal(p,restored,tolerance=1e-9)))
