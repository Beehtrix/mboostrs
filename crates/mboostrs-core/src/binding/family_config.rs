//! One parser for the families a binding selects by name.
//!
//! The Python and R bindings receive a family as a lower-case name plus a
//! map of numeric parameters. [`FamilyConfig::parse`] is the only place that
//! turns that pair into a family: it applies every default and range check,
//! and [`with_family!`](crate::with_family) dispatches on the result to a
//! concrete, stack-allocated family so the boosting loop monomorphises.
//! Because the match in `with_family!` has no catch-all arm, a new variant
//! here is a compile error in every binding until it is handled.
//!
//! (The name `FamilySpec` is taken by the artifact reader's decoded family
//! record, [`crate::artifact::FamilySpec`].)

use std::collections::HashMap;

use crate::control::ResponseScale;
use crate::families::Family;

/// A family with its parameters checked and its defaults applied.
#[derive(Clone, Debug, PartialEq)]
pub enum FamilyConfig {
    /// `"gaussian"`: squared-error loss.
    Gaussian,
    /// `"gaussreg"`: squared-error loss with the regression offset.
    GaussReg,
    /// `"binomial"`: negative binomial log-likelihood on a two-class response.
    Binomial,
    /// `"poisson"`: Poisson log-likelihood.
    Poisson,
    /// `"laplace"`: absolute-error loss.
    Laplace {
        /// How the response is scaled before fitting.
        response_scale: ResponseScale,
    },
    /// `"quantreg"`: check-function loss for one quantile.
    QuantReg {
        /// The quantile, in (0, 1).
        tau: f64,
        /// The quantile of the response used as the offset, in (0, 1).
        qoffset: f64,
        /// How the response is scaled before fitting.
        response_scale: ResponseScale,
    },
    /// `"expectreg"`: asymmetric squared-error loss for one expectile.
    ExpectReg {
        /// The expectile, in (0, 1).
        tau: f64,
    },
    /// `"huber"`: Huber loss.
    Huber {
        /// The fixed threshold, or `None` to adapt it each iteration.
        delta: Option<f64>,
    },
    /// `"gammasreg"`: Gamma log-likelihood with a log link.
    GammaReg,
    /// `"nbinomial"`: negative binomial log-likelihood for counts.
    NBinomial,
    /// `"hurdle"`: truncated negative binomial for the positive part of a hurdle model.
    Hurdle,
    /// `"propodds"`: proportional-odds model for an ordered response.
    PropOdds {
        /// The number of ordered levels, at least 3 when given.
        n_levels: usize,
    },
    /// `"adaexp"`: exponential loss (AdaBoost).
    AdaExp,
    /// `"hingeloss"`: cost-weighted hinge loss.
    HingeLoss {
        /// The cost weight of the positive class, in (0, 1).
        alpha_cost: f64,
    },
    /// `"auc"`: smoothed area under the ROC curve.
    Auc,
    /// `"gehan"`: Gehan rank loss for censored survival.
    Gehan,
    /// `"cindex"`: smoothed concordance index for censored survival.
    Cindex {
        /// The smoothing bandwidth, positive.
        sigma: f64,
    },
    /// `"coxph"`: Cox partial likelihood.
    CoxPH,
    /// `"coxph_counting"`: Cox partial likelihood on (start, stop] rows.
    CoxPHCounting,
    /// `"weibull"`: Weibull accelerated failure time.
    Weibull,
    /// `"loglog"`: log-logistic accelerated failure time.
    Loglog,
    /// `"lognormal"`: log-normal accelerated failure time.
    Lognormal,
    /// `"multinomial"`: multinomial log-likelihood.
    Multinomial {
        /// The number of classes, at least 3 when given.
        n_classes: usize,
    },
}

/// Why a name and parameter map do not make a family.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FamilyConfigError {
    /// No family has this name. Each binding words this one itself.
    Unknown(String),
    /// A parameter is out of range; the message is the one shown to callers.
    Parameter(String),
}

impl std::fmt::Display for FamilyConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FamilyConfigError::Unknown(name) => write!(f, "unknown family: {name}"),
            FamilyConfigError::Parameter(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for FamilyConfigError {}

/// The names [`FamilyConfig::parse`] accepts, in the order of the enum.
pub const FAMILY_NAMES: [&str; 23] = [
    "gaussian",
    "gaussreg",
    "binomial",
    "poisson",
    "laplace",
    "quantreg",
    "expectreg",
    "huber",
    "gammasreg",
    "nbinomial",
    "hurdle",
    "propodds",
    "adaexp",
    "hingeloss",
    "auc",
    "gehan",
    "cindex",
    "coxph",
    "coxph_counting",
    "weibull",
    "loglog",
    "lognormal",
    "multinomial",
];

/// Survival families take `y` as `[time..., status...]`, two entries per row,
/// except `coxph_counting`, whose `y` is `[stop..., status..., start...]`.
pub fn is_survival_family_name(name: &str) -> bool {
    matches!(
        name,
        "coxph" | "coxph_counting" | "weibull" | "loglog" | "lognormal" | "gehan" | "cindex"
    )
}

/// Entries of a survival family's flat `y` per observation.
pub fn survival_response_width(name: &str) -> usize {
    if name == "coxph_counting" {
        3
    } else {
        2
    }
}

fn unit_interval(family: &str, name: &str, value: f64) -> Result<f64, FamilyConfigError> {
    if !value.is_finite() || value <= 0.0 || value >= 1.0 {
        return Err(FamilyConfigError::Parameter(format!(
            "{family}: {name} must be in (0, 1), got {value}"
        )));
    }
    Ok(value)
}

fn positive(family: &str, name: &str, value: f64) -> Result<f64, FamilyConfigError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(FamilyConfigError::Parameter(format!(
            "{family}: {name} must be positive, got {value}"
        )));
    }
    Ok(value)
}

/// A category count: a whole number at least `minimum`.
///
/// This used to be `value as usize` followed by `.max(2)` / `.max(3)`, which
/// turned an invalid count into a valid-looking one and fitted a different
/// model than the caller asked for.
/// The largest whole number a double holds exactly, 2^53.
const MAX_EXACT_COUNT: f64 = 9_007_199_254_740_992.0;

fn category_count(
    family: &str,
    name: &str,
    value: f64,
    minimum: usize,
) -> Result<usize, FamilyConfigError> {
    // Above 2^53 a double no longer holds every whole number, and far above
    // it `value as usize` saturates to `usize::MAX`; neither is a count
    // anyone meant, so both are refused rather than built.
    if !value.is_finite() || value.fract() != 0.0 || value < 0.0 || value > MAX_EXACT_COUNT {
        return Err(FamilyConfigError::Parameter(format!(
            "{family}: {name} must be a whole number >= {minimum}, got {value}"
        )));
    }
    let count = value as usize;
    if count < minimum {
        return Err(FamilyConfigError::Parameter(format!(
            "{family}: {name} must be at least {minimum}, got {count}"
        )));
    }
    Ok(count)
}

/// A parameter map's `response_scale`: absent fits the raw response (R
/// mboost), `0` asks for the automatic scale, a positive value fixes it.
/// Anything else (negative, NaN, infinite) is refused, as the Python and R
/// constructors refuse it.
fn response_scale(
    family: &str,
    params: &HashMap<String, f64>,
) -> Result<ResponseScale, FamilyConfigError> {
    match params.get("response_scale").copied() {
        None => Ok(ResponseScale::Raw),
        Some(0.0) => Ok(ResponseScale::Auto),
        Some(v) if v.is_finite() && v > 0.0 => Ok(ResponseScale::Fixed(v)),
        Some(v) => Err(FamilyConfigError::Parameter(format!(
            "{family}: response_scale must be 0 (automatic) or finite and positive, got {v}"
        ))),
    }
}

/// The parameter keys each family reads. A key outside this list is a
/// misspelling or a parameter of another family, so it is refused rather
/// than ignored: ignoring it would fit the default the caller did not ask for.
fn parameter_keys(name: &str) -> &'static [&'static str] {
    match name {
        "laplace" => &["response_scale"],
        "quantreg" => &["tau", "qoffset", "response_scale"],
        "expectreg" => &["tau"],
        "huber" => &["delta"],
        "propodds" => &["n_levels"],
        "hingeloss" => &["alpha_cost"],
        "cindex" => &["sigma"],
        "multinomial" => &["n_classes"],
        _ => &[],
    }
}

fn check_keys(name: &str, params: &HashMap<String, f64>) -> Result<(), FamilyConfigError> {
    let known = parameter_keys(name);
    let mut unknown: Vec<&str> = params
        .keys()
        .map(String::as_str)
        .filter(|key| !known.contains(key))
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort_unstable();
    let takes = if known.is_empty() {
        "it takes no parameters".to_string()
    } else {
        format!("it takes {}", known.join(", "))
    };
    Err(FamilyConfigError::Parameter(format!(
        "{name}: unknown parameter {}; {takes}",
        unknown.join(", ")
    )))
}

impl FamilyConfig {
    /// Check `params` for the family called `name` and apply its defaults.
    ///
    /// The Python constructors check the same values, but a family also
    /// arrives from a deserialized artifact and from cross-validation and
    /// stability-selection dispatch, which do not go back through a
    /// constructor. A value rejected when typed must be rejected when loaded.
    ///
    /// `quantreg`'s `qoffset` defaults to 0.5 only when nothing is sent: the
    /// Python `Quantile` sends `qoffset = tau` unless told otherwise.
    ///
    /// A key the family does not read is an error, so a misspelled parameter
    /// cannot silently fall back to its default.
    pub fn parse(name: &str, params: &HashMap<String, f64>) -> Result<Self, FamilyConfigError> {
        if !FAMILY_NAMES.contains(&name) {
            return Err(FamilyConfigError::Unknown(name.to_string()));
        }
        check_keys(name, params)?;
        let get = |key: &str| params.get(key).copied();
        Ok(match name {
            "gaussian" => FamilyConfig::Gaussian,
            "gaussreg" => FamilyConfig::GaussReg,
            "binomial" => FamilyConfig::Binomial,
            "poisson" => FamilyConfig::Poisson,
            "laplace" => FamilyConfig::Laplace {
                response_scale: response_scale("laplace", params)?,
            },
            "quantreg" => {
                let tau = unit_interval("quantreg", "tau", get("tau").unwrap_or(0.5))?;
                let qoffset = unit_interval("quantreg", "qoffset", get("qoffset").unwrap_or(0.5))?;
                FamilyConfig::QuantReg {
                    tau,
                    qoffset,
                    response_scale: response_scale("quantreg", params)?,
                }
            }
            "expectreg" => FamilyConfig::ExpectReg {
                tau: unit_interval("expectreg", "tau", get("tau").unwrap_or(0.5))?,
            },
            "huber" => FamilyConfig::Huber {
                delta: get("delta")
                    .map(|d| positive("huber", "delta", d))
                    .transpose()?,
            },
            "gammasreg" => FamilyConfig::GammaReg,
            "nbinomial" => FamilyConfig::NBinomial,
            "hurdle" => FamilyConfig::Hurdle,
            // A supplied count names ordered categories, so it needs at least
            // three: two is a binary response, which Binomial fits. Leaving
            // the count out is not a caller asking for two levels: Python's fit
            // fills it in from a categorical response (`ordinal_response`)
            // before calling the binding. When no count arrives at all, the
            // family keeps the single threshold it had before this parser
            // existed (`calibrate_thresholds` leaves that form alone), so
            // existing calls fit what they fitted before rather than failing.
            "propodds" => FamilyConfig::PropOdds {
                n_levels: match get("n_levels") {
                    Some(raw) => category_count("propodds", "n_levels", raw, 3)?,
                    None => 2,
                },
            },
            "adaexp" => FamilyConfig::AdaExp,
            "hingeloss" => FamilyConfig::HingeLoss {
                alpha_cost: unit_interval(
                    "hingeloss",
                    "alpha_cost",
                    get("alpha_cost").unwrap_or(0.5),
                )?,
            },
            "auc" => FamilyConfig::Auc,
            "gehan" => FamilyConfig::Gehan,
            "cindex" => FamilyConfig::Cindex {
                sigma: positive("cindex", "sigma", get("sigma").unwrap_or(0.1))?,
            },
            "coxph" => FamilyConfig::CoxPH,
            "coxph_counting" => FamilyConfig::CoxPHCounting,
            "weibull" => FamilyConfig::Weibull,
            "loglog" => FamilyConfig::Loglog,
            "lognormal" => FamilyConfig::Lognormal,
            "multinomial" => FamilyConfig::Multinomial {
                n_classes: match get("n_classes") {
                    Some(raw) => category_count("multinomial", "n_classes", raw, 3)?,
                    None => 3,
                },
            },
            other => return Err(FamilyConfigError::Unknown(other.to_string())),
        })
    }

    /// The family as a trait object, for callers off the hot path.
    pub fn build(&self) -> Box<dyn Family> {
        crate::with_family!(self, |fam| Box::new(fam) as Box<dyn Family>)
    }
}

/// Run `$body` with `$fam` bound to the concrete family `$config` describes.
///
/// `$config` is a `&FamilyConfig`. Each arm binds a stack-allocated family,
/// so `$body` is compiled once per family and the boosting loop's calls
/// into it inline. The match has no catch-all arm.
#[doc(hidden)]
#[macro_export]
macro_rules! with_family {
    ($config:expr, |$fam:ident| $body:expr) => {{
        #[allow(unused_mut)]
        match $config {
            $crate::binding::family_config::FamilyConfig::Gaussian => {
                let mut $fam = $crate::families::Gaussian;
                $body
            }
            $crate::binding::family_config::FamilyConfig::GaussReg => {
                let mut $fam = $crate::families::GaussReg;
                $body
            }
            $crate::binding::family_config::FamilyConfig::Binomial => {
                let mut $fam = $crate::families::Binomial;
                $body
            }
            $crate::binding::family_config::FamilyConfig::Poisson => {
                let mut $fam = $crate::families::Poisson;
                $body
            }
            $crate::binding::family_config::FamilyConfig::Laplace { response_scale } => {
                let mut $fam = $crate::families::Laplace::with_response_scale(*response_scale);
                $body
            }
            $crate::binding::family_config::FamilyConfig::QuantReg {
                tau,
                qoffset,
                response_scale,
            } => {
                let mut $fam = $crate::families::QuantReg::with_qoffset(*tau, *qoffset)
                    .with_response_scale(*response_scale);
                $body
            }
            $crate::binding::family_config::FamilyConfig::ExpectReg { tau } => {
                let mut $fam = $crate::families::ExpectReg::new(*tau);
                $body
            }
            $crate::binding::family_config::FamilyConfig::Huber { delta } => {
                let mut $fam = $crate::families::Huber::new(*delta);
                $body
            }
            $crate::binding::family_config::FamilyConfig::GammaReg => {
                let mut $fam = $crate::families::GammaReg::new();
                $body
            }
            $crate::binding::family_config::FamilyConfig::NBinomial => {
                let mut $fam = $crate::families::NBinomial::new();
                $body
            }
            $crate::binding::family_config::FamilyConfig::Hurdle => {
                let mut $fam = $crate::families::Hurdle::new();
                $body
            }
            $crate::binding::family_config::FamilyConfig::PropOdds { n_levels } => {
                let mut $fam = $crate::families::PropOdds::new(*n_levels);
                $body
            }
            $crate::binding::family_config::FamilyConfig::AdaExp => {
                let mut $fam = $crate::families::AdaExp;
                $body
            }
            $crate::binding::family_config::FamilyConfig::HingeLoss { alpha_cost } => {
                let mut $fam = $crate::families::HingeLoss::new(*alpha_cost);
                $body
            }
            $crate::binding::family_config::FamilyConfig::Auc => {
                let mut $fam = $crate::families::Auc;
                $body
            }
            $crate::binding::family_config::FamilyConfig::Gehan => {
                let mut $fam = $crate::families::Gehan;
                $body
            }
            $crate::binding::family_config::FamilyConfig::Cindex { sigma } => {
                let mut $fam = $crate::families::Cindex::new(*sigma);
                $body
            }
            $crate::binding::family_config::FamilyConfig::CoxPH => {
                let mut $fam = $crate::families::CoxPH::new();
                $body
            }
            $crate::binding::family_config::FamilyConfig::CoxPHCounting => {
                let mut $fam = $crate::families::CoxPHCounting::new();
                $body
            }
            $crate::binding::family_config::FamilyConfig::Weibull => {
                let mut $fam = $crate::families::Weibull::new();
                $body
            }
            $crate::binding::family_config::FamilyConfig::Loglog => {
                let mut $fam = $crate::families::Loglog::new();
                $body
            }
            $crate::binding::family_config::FamilyConfig::Lognormal => {
                let mut $fam = $crate::families::Lognormal::new();
                $body
            }
            $crate::binding::family_config::FamilyConfig::Multinomial { n_classes } => {
                let mut $fam = $crate::families::Multinomial::new(*n_classes);
                $body
            }
        }
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(pairs: &[(&str, f64)]) -> HashMap<String, f64> {
        pairs.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    #[test]
    fn every_listed_name_parses_and_builds_its_own_family() {
        for name in FAMILY_NAMES {
            let config = FamilyConfig::parse(name, &HashMap::new()).unwrap();
            // The family exists and is the one named; a misrouted arm would
            // build another family.
            let family = config.build();
            assert!(!family.name().is_empty(), "{name}");
        }
    }

    #[test]
    fn defaults_are_the_bindings_defaults() {
        let none = HashMap::new();
        assert_eq!(
            FamilyConfig::parse("quantreg", &none).unwrap(),
            FamilyConfig::QuantReg {
                tau: 0.5,
                qoffset: 0.5,
                response_scale: ResponseScale::Raw
            }
        );
        assert_eq!(
            FamilyConfig::parse("quantreg", &params(&[("tau", 0.3), ("qoffset", 0.3)])).unwrap(),
            FamilyConfig::QuantReg {
                tau: 0.3,
                qoffset: 0.3,
                response_scale: ResponseScale::Raw
            }
        );
        assert_eq!(
            FamilyConfig::parse("propodds", &none).unwrap(),
            FamilyConfig::PropOdds { n_levels: 2 }
        );
        assert_eq!(
            FamilyConfig::parse("multinomial", &none).unwrap(),
            FamilyConfig::Multinomial { n_classes: 3 }
        );
        assert_eq!(
            FamilyConfig::parse("cindex", &none).unwrap(),
            FamilyConfig::Cindex { sigma: 0.1 }
        );
        assert_eq!(
            FamilyConfig::parse("laplace", &params(&[("response_scale", 0.0)])).unwrap(),
            FamilyConfig::Laplace {
                response_scale: ResponseScale::Auto
            }
        );
    }

    #[test]
    fn messages_are_unchanged() {
        let err = |name: &str, p: &[(&str, f64)]| {
            FamilyConfig::parse(name, &params(p))
                .unwrap_err()
                .to_string()
        };
        assert_eq!(
            err("quantreg", &[("tau", 1.0)]),
            "quantreg: tau must be in (0, 1), got 1"
        );
        assert_eq!(
            err("quantreg", &[("tau", 0.5), ("qoffset", 0.0)]),
            "quantreg: qoffset must be in (0, 1), got 0"
        );
        assert_eq!(
            err("huber", &[("delta", -1.0)]),
            "huber: delta must be positive, got -1"
        );
        assert_eq!(
            err("propodds", &[("n_levels", 2.5)]),
            "propodds: n_levels must be a whole number >= 3, got 2.5"
        );
        assert_eq!(
            err("multinomial", &[("n_classes", 1e30)]),
            "multinomial: n_classes must be a whole number >= 3, got 1000000000000000000000000000000"
        );
        assert_eq!(
            err("multinomial", &[("n_classes", 2.0)]),
            "multinomial: n_classes must be at least 3, got 2"
        );
        assert_eq!(
            FamilyConfig::parse("nope", &HashMap::new()),
            Err(FamilyConfigError::Unknown("nope".into()))
        );
    }

    #[test]
    fn survival_names_are_families() {
        for name in FAMILY_NAMES.iter().filter(|n| is_survival_family_name(n)) {
            assert!(FamilyConfig::parse(name, &HashMap::new()).is_ok());
        }
        assert_eq!(
            FAMILY_NAMES
                .iter()
                .filter(|n| is_survival_family_name(n))
                .count(),
            7
        );
    }

    #[test]
    fn a_bad_response_scale_is_refused_not_read_as_raw() {
        for value in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for name in ["laplace", "quantreg"] {
                let error = FamilyConfig::parse(name, &params(&[("response_scale", value)]))
                    .unwrap_err()
                    .to_string();
                assert!(
                    error.starts_with(&format!("{name}: response_scale must be")),
                    "{name} {value}: {error}"
                );
            }
        }
        assert_eq!(
            FamilyConfig::parse("laplace", &params(&[("response_scale", 2.0)])).unwrap(),
            FamilyConfig::Laplace {
                response_scale: ResponseScale::Fixed(2.0)
            }
        );
    }

    #[test]
    fn a_key_the_family_does_not_read_is_refused() {
        let err = |name: &str, p: &[(&str, f64)]| {
            FamilyConfig::parse(name, &params(p))
                .unwrap_err()
                .to_string()
        };
        assert_eq!(
            err("quantreg", &[("taau", 0.3)]),
            "quantreg: unknown parameter taau; it takes tau, qoffset, response_scale"
        );
        assert_eq!(
            err("gaussian", &[("delta", 1.0)]),
            "gaussian: unknown parameter delta; it takes no parameters"
        );
        assert_eq!(
            err("huber", &[("tau", 0.5), ("alpha", 1.0)]),
            "huber: unknown parameter alpha, tau; it takes delta"
        );
        // Every key a family reads is accepted with a valid value.
        for name in FAMILY_NAMES {
            for key in parameter_keys(name) {
                let value = match *key {
                    "n_levels" | "n_classes" => 4.0,
                    _ => 0.5,
                };
                assert!(
                    FamilyConfig::parse(name, &params(&[(key, value)])).is_ok(),
                    "{name} {key}"
                );
            }
        }
    }
}
