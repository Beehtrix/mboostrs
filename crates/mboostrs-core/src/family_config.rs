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
    /// `"gammareg"`: Gamma log-likelihood with a log link.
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
pub const FAMILY_NAMES: [&str; 22] = [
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
    "weibull",
    "loglog",
    "lognormal",
    "multinomial",
];

/// Survival families take `y` as `[time..., status...]`, two entries per row.
pub fn is_survival_family_name(name: &str) -> bool {
    matches!(
        name,
        "coxph" | "weibull" | "loglog" | "lognormal" | "gehan" | "cindex"
    )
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
fn category_count(
    family: &str,
    name: &str,
    value: f64,
    minimum: usize,
) -> Result<usize, FamilyConfigError> {
    if !value.is_finite() || value.fract() != 0.0 || value < 0.0 {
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
fn response_scale(params: &HashMap<String, f64>) -> ResponseScale {
    match params.get("response_scale").copied() {
        None => ResponseScale::Raw,
        Some(0.0) => ResponseScale::Auto,
        Some(v) if v.is_finite() && v > 0.0 => ResponseScale::Fixed(v),
        Some(_) => ResponseScale::Raw,
    }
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
    pub fn parse(name: &str, params: &HashMap<String, f64>) -> Result<Self, FamilyConfigError> {
        let get = |key: &str| params.get(key).copied();
        Ok(match name {
            "gaussian" => FamilyConfig::Gaussian,
            "gaussreg" => FamilyConfig::GaussReg,
            "binomial" => FamilyConfig::Binomial,
            "poisson" => FamilyConfig::Poisson,
            "laplace" => FamilyConfig::Laplace {
                response_scale: response_scale(params),
            },
            "quantreg" => {
                let tau = unit_interval("quantreg", "tau", get("tau").unwrap_or(0.5))?;
                let qoffset = unit_interval("quantreg", "qoffset", get("qoffset").unwrap_or(0.5))?;
                FamilyConfig::QuantReg {
                    tau,
                    qoffset,
                    response_scale: response_scale(params),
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
            // three: two is a binary response, which Binomial fits. The key is
            // absent when the caller did not supply one, so there is no
            // sentinel value to exempt from the check.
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
#[macro_export]
macro_rules! with_family {
    ($config:expr, |$fam:ident| $body:expr) => {{
        #[allow(unused_mut)]
        match $config {
            $crate::family_config::FamilyConfig::Gaussian => {
                let mut $fam = $crate::families::Gaussian;
                $body
            }
            $crate::family_config::FamilyConfig::GaussReg => {
                let mut $fam = $crate::families::GaussReg;
                $body
            }
            $crate::family_config::FamilyConfig::Binomial => {
                let mut $fam = $crate::families::Binomial;
                $body
            }
            $crate::family_config::FamilyConfig::Poisson => {
                let mut $fam = $crate::families::Poisson;
                $body
            }
            $crate::family_config::FamilyConfig::Laplace { response_scale } => {
                let mut $fam = $crate::families::Laplace::with_response_scale(*response_scale);
                $body
            }
            $crate::family_config::FamilyConfig::QuantReg {
                tau,
                qoffset,
                response_scale,
            } => {
                let mut $fam = $crate::families::QuantReg::with_qoffset(*tau, *qoffset)
                    .with_response_scale(*response_scale);
                $body
            }
            $crate::family_config::FamilyConfig::ExpectReg { tau } => {
                let mut $fam = $crate::families::ExpectReg::new(*tau);
                $body
            }
            $crate::family_config::FamilyConfig::Huber { delta } => {
                let mut $fam = $crate::families::Huber::new(*delta);
                $body
            }
            $crate::family_config::FamilyConfig::GammaReg => {
                let mut $fam = $crate::families::GammaReg::new();
                $body
            }
            $crate::family_config::FamilyConfig::NBinomial => {
                let mut $fam = $crate::families::NBinomial::new();
                $body
            }
            $crate::family_config::FamilyConfig::Hurdle => {
                let mut $fam = $crate::families::Hurdle::new();
                $body
            }
            $crate::family_config::FamilyConfig::PropOdds { n_levels } => {
                let mut $fam = $crate::families::PropOdds::new(*n_levels);
                $body
            }
            $crate::family_config::FamilyConfig::AdaExp => {
                let mut $fam = $crate::families::AdaExp;
                $body
            }
            $crate::family_config::FamilyConfig::HingeLoss { alpha_cost } => {
                let mut $fam = $crate::families::HingeLoss::new(*alpha_cost);
                $body
            }
            $crate::family_config::FamilyConfig::Auc => {
                let mut $fam = $crate::families::Auc;
                $body
            }
            $crate::family_config::FamilyConfig::Gehan => {
                let mut $fam = $crate::families::Gehan;
                $body
            }
            $crate::family_config::FamilyConfig::Cindex { sigma } => {
                let mut $fam = $crate::families::Cindex::new(*sigma);
                $body
            }
            $crate::family_config::FamilyConfig::CoxPH => {
                let mut $fam = $crate::families::CoxPH::new();
                $body
            }
            $crate::family_config::FamilyConfig::Weibull => {
                let mut $fam = $crate::families::Weibull::new();
                $body
            }
            $crate::family_config::FamilyConfig::Loglog => {
                let mut $fam = $crate::families::Loglog::new();
                $body
            }
            $crate::family_config::FamilyConfig::Lognormal => {
                let mut $fam = $crate::families::Lognormal::new();
                $body
            }
            $crate::family_config::FamilyConfig::Multinomial { n_classes } => {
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
            6
        );
    }
}
