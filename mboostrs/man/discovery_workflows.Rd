\name{discovery_workflows}
\alias{accumulated_local_effect}
\alias{check_declarations}
\alias{explore_table}
\alias{graph_search}
\title{Explore tables and compare candidate specifications}
\usage{
accumulated_local_effect(model, data, variable, bins = 10L,
  type = "response", parameter = NULL, weights = NULL,
  extrapolation = "clip")
explore_table(data, seed = 0L, min_correlation = 0.3)
graph_search(data, target, graph, exposure = NULL,
  temporal_order = character(), required_edges = NULL,
  forbidden_edges = NULL, folds = 5L, seed = 0L, mstop = 200L,
  min_gain = 0.01, contrast = NULL, orientation_budget = 4096L)
check_declarations(formulas, data, family = NULL, mstop = 200L,
  folds = 5L, seed = 0L, bins = 10L, contrast = NULL)
}
\arguments{
  \item{data}{A data frame. Graph and declaration comparisons use complete rows.}
  \item{seed}{Seed for the internal split.}
  \item{min_correlation}{Minimum absolute correlation required in both halves.}
  \item{model}{A fitted additive model.}
  \item{variable}{Name of the numeric variable of interest.}
  \item{bins}{Number of weighted quantile intervals.}
  \item{type}{Prediction scale, usually response or link.}
  \item{parameter}{The selected prediction parameter of a distributional model.}
  \item{weights}{Optional row weights for the effect population.}
  \item{extrapolation}{Prediction policy for rows outside training support.}
  \item{target}{Name of a numeric response.}
  \item{graph}{A list with directed and undirected edge lists, or a function
    that builds that list from one outer training fold.}
  \item{exposure}{Optional numeric exposure for graph-based contrasts.}
  \item{temporal_order}{Known order of variables.}
  \item{required_edges, forbidden_edges}{Directed pairs supplied by the analyst.}
  \item{folds}{A fold count or an in-bag weight matrix.}
  \item{mstop}{Fixed boosting budget for the compared fits.}
  \item{min_gain}{Smallest relative CRPS gain counted as predictive support.}
  \item{contrast}{Optional numeric endpoints within the observed support.}
  \item{orientation_budget}{Maximum number of partial graph orientations considered.}
  \item{formulas}{A boosting formula or named distributional formulas containing
    \code{bmono} slope or curvature declarations.}
  \item{family}{A scalar or distributional family.}
}
\description{
\code{explore_table} looks for row keys, group codes, ordered columns,
replicated numeric associations and field predictability before choosing
a response. \code{graph_search} tests candidate links on common held-out
folds and reports adjustment sets conditional on the supplied graph.
\code{accumulated_local_effect} constructs shared weighted interval queries.
\code{check_declarations} compares paired held-out scores and reports
whether an imposed spline restriction is costly, inexpensive or unresolved.
}
\value{A list of measurements and the fitted search or assessment design.}
