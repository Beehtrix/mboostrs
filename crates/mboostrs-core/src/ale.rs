//! Shared weighted accumulated local effect design and integration.

#[derive(Debug)]
/// Row membership and boundary coordinates for one ALE comparison.
pub struct AleDesign {
    /// The deduplicated weighted quantile boundaries.
    pub edges: Vec<f64>,
    /// Interval index for every input row.
    pub index: Vec<usize>,
    /// Input positions with positive weights, in input order.
    pub rows: Vec<usize>,
    /// The lower coordinates for the positive-weight rows.
    pub low: Vec<f64>,
    /// The upper coordinates for the positive-weight rows.
    pub high: Vec<f64>,
}

/// Construct equal-mass intervals and boundary queries from observation values.
pub fn design(values: &[f64], weights: &[f64], bins: usize) -> Result<AleDesign, String> {
    if values.len() != weights.len() || bins < 2 || values.iter().any(|x| !x.is_finite()) {
        return Err("ALE needs finite values, one weight per row and at least two bins".into());
    }
    if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err("ALE weights must be finite and non-negative".into());
    }
    let mut rows: Vec<_> = (0..values.len()).filter(|&i| weights[i] > 0.0).collect();
    rows.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    if rows.is_empty() {
        return Err("ALE needs positive weights".into());
    }
    let total = weights.iter().sum::<f64>();
    let mut cumulative = 0.0;
    let positions: Vec<_> = rows
        .iter()
        .map(|&i| {
            cumulative += weights[i];
            (cumulative - weights[i] / 2.0) / total
        })
        .collect();
    let mut edges: Vec<_> = (0..=bins)
        .map(|k| {
            let q = k as f64 / bins as f64;
            let idx = positions.partition_point(|p| *p <= q);
            if idx == 0 {
                values[rows[0]]
            } else if idx >= rows.len() {
                values[*rows.last().unwrap()]
            } else {
                let lo = values[rows[idx - 1]];
                let hi = values[rows[idx]];
                lo + (q - positions[idx - 1]) / (positions[idx] - positions[idx - 1]) * (hi - lo)
            }
        })
        .collect();
    edges.dedup();
    if edges.len() < 3 {
        return Err("weighted quantile boundaries collapsed to fewer than two intervals".into());
    }
    let index: Vec<_> = values
        .iter()
        .map(|&x| {
            edges
                .partition_point(|&k| k <= x)
                .saturating_sub(1)
                .min(edges.len() - 2)
        })
        .collect();
    let rows: Vec<_> = (0..values.len()).filter(|&i| weights[i] > 0.0).collect();
    let low = rows.iter().map(|&i| edges[index[i]]).collect();
    let high = rows.iter().map(|&i| edges[index[i] + 1]).collect();
    Ok(AleDesign {
        edges,
        index,
        rows,
        low,
        high,
    })
}

#[derive(Debug)]
/// Integrated ALE and the observations contributing to each interval.
pub struct AleCurve {
    /// Weighted prediction difference within each interval.
    pub local: Vec<f64>,
    /// Centered integrated effect at each midpoint.
    pub effect: Vec<f64>,
    /// Number of rows in each interval.
    pub counts: Vec<usize>,
    /// Sum of observation weights in each interval.
    pub mass: Vec<f64>,
}

/// Integrate paired boundary predictions using the supplied interval membership.
pub fn integrate(
    edges: &[f64],
    index: &[usize],
    weights: &[f64],
    lower: &[f64],
    upper: &[f64],
) -> Result<AleCurve, String> {
    if edges.len() < 3
        || index.len() != weights.len()
        || lower.len() != upper.len()
        || lower.len() != weights.iter().filter(|w| **w > 0.0).count()
        || lower.iter().chain(upper).any(|v| !v.is_finite())
    {
        return Err(
            "ALE predictions must supply both boundaries for every positive-weight row".into(),
        );
    }
    let bins = edges.len() - 1;
    let mut mass = vec![0.0; bins];
    let mut local = vec![0.0; bins];
    let mut counts = vec![0; bins];
    let mut k = 0;
    for (&i, &w) in index.iter().zip(weights) {
        if i >= bins || !w.is_finite() || w < 0.0 {
            return Err("invalid ALE interval or weight".into());
        }
        counts[i] += 1;
        if w > 0.0 {
            mass[i] += w;
            local[i] += w * (upper[k] - lower[k]);
            k += 1;
        }
    }
    let mut cumulative = 0.0;
    let mut effect = vec![0.0; bins];
    for i in 0..bins {
        if mass[i] == 0.0 {
            return Err(format!(
                "ALE interval {i} [{}, {}] has no positive-weight observations",
                edges[i],
                edges[i + 1]
            ));
        }
        local[i] /= mass[i];
        cumulative += local[i];
        effect[i] = cumulative - local[i] / 2.0;
    }
    let center =
        effect.iter().zip(&mass).map(|(a, w)| a * w).sum::<f64>() / mass.iter().sum::<f64>();
    effect.iter_mut().for_each(|v| *v -= center);
    Ok(AleCurve {
        local,
        effect,
        counts,
        mass,
    })
}

/// Intervals that violate the named shape and the accumulated change between endpoints.
pub fn shape_evidence(
    edges: &[f64],
    change: &[f64],
    shape: &str,
    low: f64,
    high: f64,
) -> Result<(Vec<(f64, f64)>, f64), String> {
    if edges.len() != change.len() + 1
        || change.is_empty()
        || !low.is_finite()
        || !high.is_finite()
        || edges
            .windows(2)
            .any(|w| w[0] >= w[1] || !w[0].is_finite() || !w[1].is_finite())
        || change.iter().any(|d| !d.is_finite())
        || low > high
        || low < edges[0]
        || high > edges[edges.len() - 1]
    {
        return Err(
            "ALE contrast needs ordered, finite endpoints within the observed support".into(),
        );
    }
    let (first, second) = match shape {
        "increasing" => (1, 0),
        "decreasing" => (-1, 0),
        "convex" => (0, 1),
        "concave" => (0, -1),
        "increasing_convex" => (1, 1),
        "increasing_concave" => (1, -1),
        "decreasing_convex" => (-1, 1),
        "decreasing_concave" => (-1, -1),
        _ => return Err(format!("unsupported ALE shape {shape:?}")),
    };
    let slopes: Vec<_> = change
        .iter()
        .zip(edges.windows(2))
        .map(|(d, x)| d / (x[1] - x[0]))
        .collect();
    let eps = 1e-9 * slopes.iter().fold(1.0_f64, |a, b| a.max(b.abs()));
    let mut violations = Vec::new();
    let mut gain = 0.0;
    for (i, slope) in slopes.iter().enumerate() {
        if *slope * (first as f64) < -eps {
            violations.push((edges[i], edges[i + 1]));
        }
        if i > 0 && (*slope - slopes[i - 1]) * (second as f64) < -eps {
            violations.push((edges[i - 1], edges[i + 1]));
        }
        gain += slope * (high.min(edges[i + 1]) - low.max(edges[i])).max(0.0);
    }
    Ok((violations, gain))
}

/// Estimate the paired cost of a restriction relative to a practical cutoff.
pub fn restriction_cost(
    restricted: &[f64],
    unrestricted: &[f64],
    relative_cutoff: f64,
) -> Result<(f64, f64, &'static str), String> {
    if restricted.len() != unrestricted.len()
        || restricted.len() < 2
        || unrestricted
            .iter()
            .chain(restricted)
            .any(|v| !v.is_finite())
        || !relative_cutoff.is_finite()
        || relative_cutoff < 0.0
    {
        return Err(
            "restriction comparison needs two or more finite paired scores and a valid cutoff"
                .into(),
        );
    }
    let n = restricted.len() as f64;
    let mean = restricted
        .iter()
        .zip(unrestricted)
        .map(|(r, u)| r - u)
        .sum::<f64>()
        / n;
    let ss = restricted
        .iter()
        .zip(unrestricted)
        .map(|(r, u)| (r - u - mean).powi(2))
        .sum::<f64>();
    let se = (ss / (n * (n - 1.0))).sqrt();
    let base = unrestricted.iter().sum::<f64>() / n;
    let cutoff = relative_cutoff * base.abs().max(f64::EPSILON);
    let verdict = if mean - se > cutoff {
        "costly"
    } else if mean + se <= cutoff {
        "inexpensive"
    } else {
        "unresolved"
    };
    Ok((mean, se, verdict))
}

/// Difference between two ALE curves on the same grid and its root mean square.
pub fn compare_curves(left: &[f64], right: &[f64]) -> Result<(Vec<f64>, f64), String> {
    if left.len() != right.len()
        || left.is_empty()
        || left.iter().chain(right).any(|v| !v.is_finite())
    {
        return Err("ALE curves must have the same finite grid".into());
    }
    let differences: Vec<f64> = left.iter().zip(right).map(|(a, b)| a - b).collect();
    let rmse = (differences.iter().map(|d| d * d).sum::<f64>() / left.len() as f64).sqrt();
    Ok((differences, rmse))
}
