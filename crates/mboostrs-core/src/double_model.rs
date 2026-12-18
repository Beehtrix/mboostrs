//! Family-specific spread targets and weighting for a double model.

/// Positive-response and count families use a unit-deviance spread proxy.
/// Gaussian, Student-t, and log-normal fits use squared residuals on their fitted scale.
pub fn spread_target(family: &str, observed: &[f64], mean: &[f64]) -> Result<Vec<f64>, String> {
    if observed.len() != mean.len() {
        return Err("outcomes and out-of-fold means must align".into());
    }
    observed
        .iter()
        .zip(mean)
        .map(|(&y, &mu)| {
            if !y.is_finite() || !mu.is_finite() {
                return Err("spread targets need finite outcomes and out-of-fold means".into());
            }
            let score = match family {
                "GammaLSS" if y > 0.0 && mu > 0.0 => 2.0 * (-(y / mu).ln() + (y - mu) / mu),
                "NBinomialLSS" if y >= 0.0 && y == y.floor() && mu > 0.0 => {
                    let first = if y > 0.0 { y * (y / mu).ln() } else { 0.0 };
                    let second = (y + 1.0) * ((y + 1.0) / (mu + 1.0)).ln();
                    2.0 * (first - second) * (1.0 + 1.0 / mu)
                }
                "GammaLSS" => {
                    return Err("Gamma spread requires a positive response and mean".into())
                }
                "NBinomialLSS" => {
                    return Err(
                        "count spread needs non-negative integer outcomes and positive means"
                            .into(),
                    )
                }
                "GaussianLSS" | "LogNormalLSS" | "StudentTLSS" => (y - mu).powi(2),
                _ => return Err(format!("unsupported double-model family {family:?}")),
            };
            if !score.is_finite() {
                return Err("the spread target overflowed".into());
            }
            Ok(score.max(0.0))
        })
        .collect()
}

/// Weight a mean fit by inverse fitted variance, retaining any prior zero weights.
pub fn mean_weights(prior: &[f64], spread: &[f64]) -> Result<Vec<f64>, String> {
    if prior.len() != spread.len() {
        return Err("prior weights and spread predictions must align".into());
    }
    let mut n = 0;
    let mut total = 0.0;
    let mut weights = Vec::with_capacity(prior.len());
    for (&w, &v) in prior.iter().zip(spread) {
        if !w.is_finite() || w < 0.0 {
            return Err("prior weights must be finite and non-negative".into());
        }
        if w == 0.0 {
            weights.push(0.0);
            continue;
        }
        if !v.is_finite() || v <= 0.0 {
            return Err("positive-weight rows require a finite positive spread prediction".into());
        }
        let weight = w / v;
        weights.push(weight);
        total += weight;
        n += 1;
    }
    if n == 0 || total <= 0.0 || !total.is_finite() {
        return Err("inverse-spread weights must have finite positive total weight".into());
    }
    let average = total / n as f64;
    weights.iter_mut().for_each(|w| *w /= average);
    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_is_zero_at_the_mean() {
        for f in ["GaussianLSS", "GammaLSS", "NBinomialLSS"] {
            assert_eq!(spread_target(f, &[1.0], &[1.0]).unwrap(), vec![0.0]);
        }
        assert_eq!(
            spread_target("GaussianLSS", &[-1.0], &[2.0]).unwrap(),
            vec![9.0]
        );
        assert!(spread_target("GammaLSS", &[0.0], &[1.0]).is_err());
    }

    #[test]
    fn inverse_weights_preserve_zero_rows_and_normalize_positive_weights() {
        assert_eq!(
            mean_weights(&[1.0, 0.0, 2.0], &[2.0, f64::NAN, 4.0]).unwrap(),
            vec![1.0, 0.0, 1.0]
        );
        assert!(mean_weights(&[1.0], &[0.0]).is_err());
    }
}
