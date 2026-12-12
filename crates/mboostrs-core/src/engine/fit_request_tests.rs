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
        &FitRequest::new(&control)
            .resume(&warm, &mut learners(&x, &z, &w), yv, wv, &mut Gaussian)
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
            .step_coefs(&path.coefs)
            .df_trace()
            .unwrap()
    );
    let fast = AicRequest::new(&l, sel, nu).fast().df_trace().unwrap();
    assert_eq!(try_compute_aic_trace_fast(&l, sel, nu).unwrap(), fast);
    assert_eq!(
        try_compute_aic_trace_fast_steps(&l, sel, Some(&path.coefs), nu).unwrap(),
        AicRequest::new(&l, sel, nu)
            .step_coefs(&path.coefs)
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

#[test]
fn fast_is_refused_for_given_hat_matrices() {
    let hats = [Array2::<f64>::eye(3)];
    let error = AicRequest::from_hats(&hats, &[0], 0.1)
        .fast()
        .df_trace()
        .unwrap_err();
    assert!(
        error.to_string().contains("fast applies to learners"),
        "{error}"
    );
    let direct = AicRequest::from_hats(&hats, &[0, 0], 0.1)
        .df_trace()
        .unwrap()
        .unwrap();
    assert_eq!(
        direct,
        try_compute_aic_trace_from_hats(&hats, &[0, 0], 0.1).unwrap()
    );
}
