//! Python adapters for shared discovery calculations.

use mboostrs_core::{ale, double_model, graph_search, preexplore, table_exploration};
use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type AleDesignResult = (Vec<f64>, Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>);
type AleCurveResult = (Vec<f64>, Vec<f64>, Vec<usize>, Vec<f64>);
type ColumnScore = Option<(usize, f64, f64)>;

#[pyfunction]
fn double_spread_target(family: &str, observed: Vec<f64>, mean: Vec<f64>) -> PyResult<Vec<f64>> {
    double_model::spread_target(family, &observed, &mean).map_err(PyValueError::new_err)
}

#[pyfunction]
fn double_mean_weights(prior: Vec<f64>, spread: Vec<f64>) -> PyResult<Vec<f64>> {
    double_model::mean_weights(&prior, &spread).map_err(PyValueError::new_err)
}

#[pyfunction]
fn declaration_restriction_cost(
    restricted: Vec<f64>,
    unrestricted: Vec<f64>,
    relative_cutoff: f64,
) -> PyResult<(f64, f64, String)> {
    ale::restriction_cost(&restricted, &unrestricted, relative_cutoff)
        .map(|(mean, se, verdict)| (mean, se, verdict.into()))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn ale_compare_curves(left: Vec<f64>, right: Vec<f64>) -> PyResult<(Vec<f64>, f64)> {
    ale::compare_curves(&left, &right).map_err(PyValueError::new_err)
}

#[pyfunction]
fn ale_design(values: Vec<f64>, weights: Vec<f64>, bins: usize) -> PyResult<AleDesignResult> {
    let d = ale::design(&values, &weights, bins).map_err(PyValueError::new_err)?;
    Ok((d.edges, d.index, d.rows, d.low, d.high))
}

#[pyfunction]
fn ale_integrate(
    edges: Vec<f64>,
    index: Vec<usize>,
    weights: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
) -> PyResult<AleCurveResult> {
    let c =
        ale::integrate(&edges, &index, &weights, &lower, &upper).map_err(PyValueError::new_err)?;
    Ok((c.local, c.effect, c.counts, c.mass))
}

#[pyfunction]
fn ale_shape(
    edges: Vec<f64>,
    change: Vec<f64>,
    shape: &str,
    low: f64,
    high: f64,
) -> PyResult<(Vec<(f64, f64)>, f64)> {
    ale::shape_evidence(&edges, &change, shape, low, high).map_err(PyValueError::new_err)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn causal_graph_candidates(
    nodes: Vec<String>,
    directed: Vec<(String, String)>,
    undirected: Vec<(String, String)>,
    target: &str,
    exposure: Option<String>,
    temporal: Vec<String>,
    required: Vec<(String, String)>,
    forbidden: Vec<(String, String)>,
    orientation_budget: usize,
) -> PyResult<String> {
    graph_search::graph_candidates(
        &nodes,
        &directed,
        &undirected,
        target,
        exposure.as_deref(),
        &temporal,
        &required,
        &forbidden,
        orientation_budget,
    )
    .map(|x| x.to_string())
    .map_err(PyValueError::new_err)
}

#[pyfunction]
fn explore_table_structure(
    names: Vec<String>,
    columns: Vec<Vec<f64>>,
    categorical: Vec<bool>,
    halves: Vec<usize>,
    min_correlation: f64,
) -> PyResult<String> {
    table_exploration::explore(&names, &columns, &categorical, &halves, min_correlation)
        .map(|x| x.to_string())
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn explore_table_predictability(
    values: PyReadonlyArray2<'_, f64>,
    categorical: Vec<usize>,
    assignment: Vec<usize>,
    seed: u64,
) -> PyResult<Vec<ColumnScore>> {
    preexplore::table_predictability(
        &values.as_array().to_owned(),
        &categorical,
        &assignment,
        seed,
    )
    .map_err(crate::mboostrs_error_to_pyerr)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(double_spread_target, m)?)?;
    m.add_function(wrap_pyfunction!(double_mean_weights, m)?)?;
    m.add_function(wrap_pyfunction!(declaration_restriction_cost, m)?)?;
    m.add_function(wrap_pyfunction!(ale_compare_curves, m)?)?;
    m.add_function(wrap_pyfunction!(ale_design, m)?)?;
    m.add_function(wrap_pyfunction!(ale_integrate, m)?)?;
    m.add_function(wrap_pyfunction!(ale_shape, m)?)?;
    m.add_function(wrap_pyfunction!(causal_graph_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(explore_table_structure, m)?)?;
    m.add_function(wrap_pyfunction!(explore_table_predictability, m)?)?;
    Ok(())
}
