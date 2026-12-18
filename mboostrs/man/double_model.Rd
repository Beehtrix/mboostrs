\name{double_model}
\alias{double_model}
\alias{predict.mboostrs_double_model}
\title{Fit separate location and spread formulas}
\usage{
double_model(mean_formula, spread_formula, data,
  family = GaussianLSS(), folds = 5L, seed = 0L,
  mstop = 200L, rounds = 3L, weights = NULL)
\method{predict}{mboostrs_double_model}(object, newdata, ...)
}
\arguments{
  \item{mean_formula, spread_formula}{Formulas for location and spread. The
    spread formula's left-hand side is replaced by the out-of-fold spread target.}
  \item{data}{A complete training data frame.}
  \item{family}{GaussianLSS, GammaLSS or NBinomialLSS.}
  \item{folds}{A fold count or in-bag weight matrix.}
  \item{seed}{Seed for the fold assignment.}
  \item{mstop}{Fixed scalar stopping budget per fit.}
  \item{rounds}{At most three mean and spread fits.}
  \item{weights}{Optional case weights.}
  \item{object}{A fitted double model.}
  \item{newdata}{Rows to predict.}
  \item{...}{Reserved.}
}
\description{
Refit separate formulas using out-of-fold residuals or unit deviances as
targets for the spread. The fitted spread reweights the next mean fit.
The comparison uses the supplied formula terms and stopping budget.
}
\value{
The fitted mean and spread models, formulas and final alternation inputs.
Prediction returns a list of response-scale \code{mu} and \code{sigma}.
For GammaLSS and NBinomialLSS, \code{sigma} is the shape or size.
}
