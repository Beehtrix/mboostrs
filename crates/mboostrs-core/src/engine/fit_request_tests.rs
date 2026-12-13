//! `FitRequest` and `AicRequest` against the deprecated entry points they
//! replace: every wrapper must keep returning what it returned before.
#![allow(deprecated)]

use super::*;
use crate::families::Gaussian;
use crate::learners::{prepare_bbs, prepare_scalar_bols};
use ndarray::Array1;

fn problem() -> (Array1<f64>, Array1<f64>, Array1<f64>, Array1<f64>) {
    let n = 80;
    let x = Array1::from_iter((0..n).map(|i| (i as f64) / (n as f64)));
    let z = Array1::from_iter((0..n).map(|i| ((i * 37) % n) as f64 / (n as f64)));
    let y =
        Array1::from_iter((0..n).map(|i| (6.0 * x[i]).sin() + 0.5 * z[i] + 0.01 * (i % 7) as f64));
    let w = Array1::ones(n);
    (x, z, y, w)
}

fn learners(x: &Array1<f64>, z: &Array1<f64>, w: &Array1<f64>) -> Vec<PreparedLearner> {
    vec![
        prepare_scalar_bols(x.view(), w.view(), 0.0, true, "x", None),
        prepare_bbs(z.view(), w.view(), 8, 3, 2, 4.0, false, "z"),
    ]
}

fn same(a: &BoostingPath, b: &BoostingPath) {
    assert_eq!(a.selected, b.selected);
    assert_eq!(a.offset.to_bits(), b.offset.to_bits());
    assert_eq!(a.risk, b.risk);
    assert_eq!(a.coefs, b.coefs);
    assert_eq!(a.increments.len(), b.increments.len());
    assert_eq!(a.fitted, b.fitted);
}

#[test]
fn every_fit_wrapper_matches_its_request() {
    let (x, z, y, w) = problem();
    let control = BoostControl::new(30, 0.1).unwrap();
    let offset = Array1::from_iter((0..y.len()).map(|i| 0.01 * i as f64));
    let run = |request: FitRequest<'_>| {
        request
            .run(&mut learners(&x, &z, &w), y.view(), w.view(), &mut Gaussian)
            .unwrap()
    };
    let mut l = learners(&x, &z, &w);
    let mut fam = Gaussian;
    let (yv, wv) = (y.view(), w.view());

    same(
        &fit(&mut l, yv, wv, &mut fam, &control, None),
        &run(FitRequest::new(&control)),
    );
    same(
        &try_fit(&mut l, yv, wv, &mut fam, &control, Some(0.3)).unwrap(),
        &run(FitRequest::new(&control).offset(Offset::Scalar(0.3))),
    );
    same(
        &try_fit_with(&mut l, yv, wv, &mut fam, &control, None, false).unwrap(),
        &run(FitRequest::new(&control).increments(false)),
    );
    same(
        &try_fit_with_vector_offset(&mut l, yv, wv, &mut fam, &control, offset.view(), true)
            .unwrap(),
        &run(FitRequest::new(&control).offset(Offset::Vector(offset.view()))),
    );
    same(
        &try_fit_profiled(&mut l, yv, wv, &mut fam, &control, None, true).unwrap(),
        &run(FitRequest::new(&control).profile(true)),
    );
    assert_eq!(
        try_fit_selected(&mut l, yv, wv, &mut fam, &control, None).unwrap(),
        run(FitRequest::new(&control).selected_only()).selected
    );
    assert_eq!(
        try_fit_selected_with_vector_offset(&mut l, yv, wv, &mut fam, &control, offset.view())
            .unwrap(),
        run(FitRequest::new(&control)
            .offset(Offset::Vector(offset.view()))
            .selected_only())
        .selected
    );

    let short = run(FitRequest::new(&BoostControl::new(10, 0.1).unwrap()));
    let warm = WarmStart::from_path(&short);
    same(
        &try_fit_continue(&mut l, yv, wv, &mut fam, &control, &warm).unwrap(),
        &ResumeRequest::new(&control, &warm)
            .run(&mut learners(&x, &z, &w), yv, wv, &mut Gaussian)
            .unwrap(),
    );
}

#[test]
fn held_out_weights_match_the_wrapper_and_are_checked() {
    let (x, z, y, w) = problem();
    let n = y.len();
    let train = Array1::from_iter((0..n).map(|i| if i % 4 == 0 { 0.0 } else { 1.0 }));
    let held = Array1::from_iter((0..n).map(|i| if i % 4 == 0 { 2.0 } else { 0.0 }));
    let control = BoostControl::new(20, 0.1)
        .unwrap()
        .with_risk(RiskKind::Oobag);
    let old = try_fit_with_oob_weights(
        &mut learners(&x, &z, &train),
        y.view(),
        train.view(),
        &mut Gaussian,
        &control,
        None,
        None,
        held.view(),
    )
    .unwrap();
    let new = FitRequest::new(&control)
        .increments(false)
        .oob_weights(held.view())
        .run(
            &mut learners(&x, &z, &train),
            y.view(),
            train.view(),
            &mut Gaussian,
        )
        .unwrap();
    same(&old, &new);

    let short = Array1::<f64>::ones(n - 1);
    let error = FitRequest::new(&control)
        .oob_weights(short.view())
        .run(&mut learners(&x, &z, &w), y.view(), w.view(), &mut Gaussian)
        .unwrap_err();
    assert!(error.to_string().contains("oob_weights has"), "{error}");
}

#[test]
fn option_converts_to_the_offset_it_always_meant() {
    assert!(matches!(Offset::from(None), Offset::Family));
    assert!(matches!(Offset::from(Some(1.5)), Offset::Scalar(v) if v == 1.5));
}

#[test]
fn every_trace_wrapper_matches_its_request() {
    let (x, z, y, w) = problem();
    let control = BoostControl::new(25, 0.1).unwrap();
    let mut l = learners(&x, &z, &w);
    let path = FitRequest::new(&control)
        .run(&mut l, y.view(), w.view(), &mut Gaussian)
        .unwrap();
    let (sel, nu) = (&path.selected[..], 0.1);
    let exact = AicRequest::new(&l, sel, nu).df_trace().unwrap();
    assert!(exact.is_some());
    assert_eq!(try_compute_aic_trace(&l, sel, nu).unwrap(), exact);
    assert_eq!(
        try_compute_aic_trace_steps(&l, sel, Some(&path.coefs), nu).unwrap(),
        AicRequest::new(&l, sel, nu)
            .step_coefs(path.coefs.as_slice())
            .df_trace()
            .unwrap()
    );
    let fast = AicRequest::new(&l, sel, nu).fast().df_trace().unwrap();
    assert_eq!(try_compute_aic_trace_fast(&l, sel, nu).unwrap(), fast);
    assert_eq!(
        try_compute_aic_trace_fast_steps(&l, sel, Some(&path.coefs), nu).unwrap(),
        AicRequest::new(&l, sel, nu)
            .step_coefs(path.coefs.as_slice())
            .fast()
            .df_trace()
            .unwrap()
    );
    let (aic, mstop) = AicRequest::new(&l, sel, nu)
        .aic("corrected", &path.risk, y.len() as f64, 2.0, 1.0)
        .unwrap()
        .unwrap();
    assert_eq!(
        (aic, mstop),
        try_compute_aic(
            "corrected",
            &path.risk,
            &exact.unwrap(),
            y.len() as f64,
            2.0,
            1.0
        )
        .unwrap()
    );
}

/// What a wrapper returned before 0.3.0: the engine run with the options
/// that wrapper's body built, written out here rather than through
/// `FitRequest`, so a wrapper that forwards to the wrong request fails.
fn before(
    control: &BoostControl,
    offset_override: Option<f64>,
    options: FitOptions,
    warm: Option<&WarmStart<'_>>,
) -> BoostingPath {
    let (x, z, y, w) = problem();
    try_fit_with_options_warm(
        &mut learners(&x, &z, &w),
        y.view(),
        w.view(),
        &mut Gaussian,
        control,
        offset_override,
        options,
        warm,
    )
    .unwrap()
}

/// `same`, plus the parts of the report a wrapper's options decide.
fn same_with_report(a: &BoostingPath, b: &BoostingPath) {
    same(a, b);
    assert_eq!(a.report.instrumentation, b.report.instrumentation);
    assert_eq!(a.report.completed_mstop, b.report.completed_mstop);
    assert_eq!(a.report.n_observations, b.report.n_observations);
}

#[test]
fn every_fit_wrapper_returns_what_it_returned_before_0_3() {
    let (x, z, y, w) = problem();
    let control = BoostControl::new(30, 0.1).unwrap();
    let profiled = control
        .clone()
        .with_instrumentation(InstrumentationLevel::Summary);
    let offset = Array1::from_iter((0..y.len()).map(|i| 0.01 * i as f64));
    let with_vector = |mut options: FitOptions| {
        options.offset_vec = Some(offset.clone());
        options
    };
    let mut fam = Gaussian;
    let (yv, wv) = (y.view(), w.view());
    let l = || learners(&x, &z, &w);

    same_with_report(
        &fit(&mut l(), yv, wv, &mut fam, &control, Some(0.2)),
        &before(&control, Some(0.2), FitOptions::public(true), None),
    );
    same_with_report(
        &try_fit(&mut l(), yv, wv, &mut fam, &control, None).unwrap(),
        &before(&control, None, FitOptions::public(true), None),
    );
    for store in [true, false] {
        same_with_report(
            &fit_with(&mut l(), yv, wv, &mut fam, &control, Some(0.2), store),
            &before(&control, Some(0.2), FitOptions::public(store), None),
        );
        same_with_report(
            &try_fit_with(&mut l(), yv, wv, &mut fam, &control, None, store).unwrap(),
            &before(&control, None, FitOptions::public(store), None),
        );
        same_with_report(
            &try_fit_with_vector_offset(&mut l(), yv, wv, &mut fam, &control, offset.view(), store)
                .unwrap(),
            &before(&control, None, with_vector(FitOptions::public(store)), None),
        );
        same_with_report(
            &try_fit_profiled(&mut l(), yv, wv, &mut fam, &control, None, store).unwrap(),
            &before(&profiled, None, FitOptions::public(store), None),
        );
        same_with_report(
            &fit_profiled(&mut l(), yv, wv, &mut fam, &control, Some(0.2), store),
            &before(&profiled, Some(0.2), FitOptions::public(store), None),
        );
    }
    assert_eq!(
        fit_selected(&mut l(), yv, wv, &mut fam, &control, Some(0.2)),
        before(&control, Some(0.2), FitOptions::selected_only(), None).selected
    );
    assert_eq!(
        try_fit_selected(&mut l(), yv, wv, &mut fam, &control, None).unwrap(),
        before(&control, None, FitOptions::selected_only(), None).selected
    );
    assert_eq!(
        try_fit_selected_with_vector_offset(&mut l(), yv, wv, &mut fam, &control, offset.view())
            .unwrap(),
        before(
            &control,
            None,
            with_vector(FitOptions::selected_only()),
            None
        )
        .selected
    );

    let short = FitRequest::new(&BoostControl::new(10, 0.1).unwrap())
        .run(&mut l(), yv, wv, &mut fam)
        .unwrap();
    let warm = WarmStart::from_path(&short);
    same_with_report(
        &try_fit_continue(&mut l(), yv, wv, &mut fam, &control, &warm).unwrap(),
        &before(
            &control,
            Some(warm.offset),
            FitOptions::public(!warm.increments.is_empty()),
            Some(&warm),
        ),
    );
}

#[cfg(feature = "instrumentation-baseline")]
#[test]
fn the_report_free_wrapper_keeps_no_increments() {
    let (x, z, y, w) = problem();
    let control = BoostControl::new(30, 0.1).unwrap();
    let mut options = FitOptions::public(false);
    options.collect_report = false;
    let path = try_fit_without_report(
        &mut learners(&x, &z, &w),
        y.view(),
        w.view(),
        &mut Gaussian,
        &control,
        Some(0.2),
    )
    .unwrap();
    assert!(path.increments.is_empty());
    same_with_report(&path, &before(&control, Some(0.2), options, None));
}

#[test]
fn the_held_out_weight_wrapper_returns_what_it_returned_before_0_3() {
    let (x, z, y, _) = problem();
    let n = y.len();
    let train = Array1::from_iter((0..n).map(|i| if i % 4 == 0 { 0.0 } else { 1.0 }));
    let held = Array1::from_iter((0..n).map(|i| if i % 4 == 0 { 2.0 } else { 0.0 }));
    let offset = Array1::from_iter((0..n).map(|i| 0.01 * i as f64));
    let control = BoostControl::new(20, 0.1)
        .unwrap()
        .with_risk(RiskKind::Oobag);
    let wrapper = |offset_override: Option<f64>, offset_vec: Option<ArrayView1<f64>>| {
        try_fit_with_oob_weights(
            &mut learners(&x, &z, &train),
            y.view(),
            train.view(),
            &mut Gaussian,
            &control,
            offset_override,
            offset_vec,
            held.view(),
        )
    };
    let expected = |offset_override: Option<f64>, offset_vec: Option<&Array1<f64>>| {
        let mut options = FitOptions::public(false);
        options.offset_vec = offset_vec.cloned();
        options.oob_weights = Some(held.clone());
        try_fit_with_options_warm(
            &mut learners(&x, &z, &train),
            y.view(),
            train.view(),
            &mut Gaussian,
            &control,
            // A vector offset took the place of a scalar one.
            if offset_vec.is_some() {
                None
            } else {
                offset_override
            },
            options,
            None,
        )
        .unwrap()
    };
    same_with_report(&wrapper(None, None).unwrap(), &expected(None, None));
    same_with_report(
        &wrapper(Some(0.3), None).unwrap(),
        &expected(Some(0.3), None),
    );
    same_with_report(
        &wrapper(None, Some(offset.view())).unwrap(),
        &expected(None, Some(&offset)),
    );
    same_with_report(
        &wrapper(Some(0.3), Some(offset.view())).unwrap(),
        &expected(Some(0.3), Some(&offset)),
    );

    for bad in [f64::NAN, f64::INFINITY, -1.0] {
        let mut weights = held.clone();
        weights[0] = bad;
        let error = try_fit_with_oob_weights(
            &mut learners(&x, &z, &train),
            y.view(),
            train.view(),
            &mut Gaussian,
            &control,
            None,
            None,
            weights.view(),
        )
        .unwrap_err();
        assert!(
            matches!(&error, MboostrsError::Control(message)
                if message == "oob_weights must be finite and non-negative"),
            "{bad}: {error}"
        );
    }
}

#[test]
fn an_aic_request_debug_names_its_sizes_not_its_learners() {
    let (x, z, _, w) = problem();
    let learners = learners(&x, &z, &w);
    let coefs = vec![vec![0.0]; 2];
    let text = format!(
        "{:?}",
        AicRequest::new(&learners, &[0, 1], 0.1).step_coefs(coefs.as_slice())
    );
    assert_eq!(
        text,
        "AicRequest { learners: 2, selected: [0, 1], nu: 0.1, step_coefs: Some(2), fast: false }"
    );
    // `None` is accepted directly, as a caller holding an `Option` has it.
    assert!(AicRequest::new(&learners, &[0], 0.1)
        .step_coefs(None)
        .step_coefs
        .is_none());
}
