//! Target-free checks for row keys and replicated associations.

use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

fn level(value: f64) -> u64 {
    if value == 0.0 {
        0
    } else {
        value.to_bits()
    }
}

fn levels(col: &[f64]) -> HashSet<u64> {
    col.iter()
        .filter(|x| x.is_finite())
        .map(|x| level(*x))
        .collect()
}

fn correlation(pairs: impl Iterator<Item = (f64, f64)> + Clone) -> Option<f64> {
    let (mut n, mut x_mean, mut y_mean) = (0., 0., 0.);
    for (x, y) in pairs.clone() {
        n += 1.;
        x_mean += x;
        y_mean += y;
    }
    if n < 8.0 {
        return None;
    }
    x_mean /= n;
    y_mean /= n;
    let (mut xx, mut yy, mut xy) = (0., 0., 0.);
    for (x, y) in pairs {
        let (x, y) = (x - x_mean, y - y_mean);
        xx += x * x;
        yy += y * y;
        xy += x * y;
    }
    (xx > 0.0 && yy > 0.0).then(|| xy / (xx * yy).sqrt())
}

fn conditional_cor(x: &[f64], y: &[f64], z: &[f64], rows: &[usize], discrete: bool) -> Option<f64> {
    let complete = rows
        .iter()
        .copied()
        .filter(|&i| x[i].is_finite() && y[i].is_finite() && z[i].is_finite());
    if !discrete {
        let rxy = correlation(complete.clone().map(|i| (x[i], y[i])))?;
        let rxz = correlation(complete.clone().map(|i| (x[i], z[i])))?;
        let ryz = correlation(complete.map(|i| (y[i], z[i])))?;
        let denominator = ((1.0 - rxz * rxz) * (1.0 - ryz * ryz)).sqrt();
        return (denominator > 1e-10).then_some(((rxy - rxz * ryz) / denominator).clamp(-1., 1.));
    }
    let mut groups = HashMap::<u64, (f64, f64, f64)>::new();
    for i in complete.clone() {
        let stat = groups.entry(level(z[i])).or_default();
        stat.0 += 1.;
        stat.1 += x[i];
        stat.2 += y[i];
    }
    correlation(complete.filter_map(|i| {
        let (n, mx, my) = groups[&level(z[i])];
        (n >= 2.).then_some((x[i] - mx / n, y[i] - my / n))
    }))
}

/// Summarize candidate keys and associations that repeat with the same sign.
pub fn explore(
    names: &[String],
    cols: &[Vec<f64>],
    categorical: &[bool],
    half: &[usize],
    min_correlation: f64,
) -> Result<Value, String> {
    let n = half.len();
    let p = cols.len();
    if n < 16
        || p < 2
        || names.len() != p
        || categorical.len() != p
        || cols.iter().any(|x| x.len() != n)
        || half.iter().any(|b| *b > 1)
        || !(0.0..=1.0).contains(&min_correlation)
    {
        return Err(
            "table exploration needs aligned columns, at least 16 rows and a two-way split".into(),
        );
    }
    let rows = [
        (0..n).filter(|&i| half[i] == 0).collect::<Vec<_>>(),
        (0..n).filter(|&i| half[i] == 1).collect::<Vec<_>>(),
    ];
    let all_rows: Vec<_> = (0..n).collect();
    let mut one_column_keys = Vec::new();
    let mut joint_keys = Vec::new();
    let mut group_codes = Vec::new();
    let mut time_indexes = Vec::new();
    let mut columns = Vec::new();
    let mut counts = Vec::new();
    for (j, col) in cols.iter().enumerate() {
        let values = levels(col);
        let count = values.len();
        counts.push(count);
        let observed = col.iter().filter(|x| x.is_finite()).count();
        if count == n {
            one_column_keys.push(&names[j]);
        }
        if (2..=n / 4).contains(&count) {
            let integer = col
                .iter()
                .filter(|x| x.is_finite())
                .all(|x| x.fract() == 0.0);
            if categorical[j] || integer {
                group_codes.push(j);
            }
        }
        let ordered = !categorical[j]
            && count >= 3
            && col.iter().all(|x| x.is_finite())
            && (col.windows(2).all(|x| x[0] <= x[1]) || col.windows(2).all(|x| x[0] >= x[1]));
        if ordered {
            time_indexes.push(j);
        }
        columns.push(
            json!({"column": names[j], "observed":observed, "distinct":count,
                           "missing":n-observed, "categorical": categorical[j]}),
        );
    }
    let mut replicated = Vec::new();
    for a in 0..p {
        for b in a + 1..p {
            let (x, y) = (&cols[a], &cols[b]);
            if counts[a] < n
                && counts[b] < n
                && counts[a].saturating_mul(counts[b]) >= n
                && x.iter().chain(y).all(|v| v.is_finite())
                && x.iter()
                    .zip(y)
                    .map(|(x, y)| (level(*x), level(*y)))
                    .collect::<HashSet<_>>()
                    .len()
                    == n
            {
                joint_keys.push([&names[a], &names[b]]);
            }
            if categorical[a] || categorical[b] {
                continue;
            }
            let pair_cor = |rows: &[usize]| {
                correlation(
                    rows.iter()
                        .map(|&i| (x[i], y[i]))
                        .filter(|(x, y)| x.is_finite() && y.is_finite()),
                )
            };
            let (Some(r0), Some(r1)) = (pair_cor(&rows[0]), pair_cor(&rows[1])) else {
                continue;
            };
            if r0.abs().min(r1.abs()) < min_correlation || r0.signum() != r1.signum() {
                continue;
            }
            let full = pair_cor(&all_rows).unwrap_or((r0 + r1) / 2.);
            let mut alternatives = Vec::new();
            for z in (0..p).filter(|&z| z != a && z != b && counts[z] >= 2) {
                let group = group_codes.contains(&z);
                if categorical[z] && !group {
                    continue;
                }
                let (Some(c0), Some(c1)) = (
                    conditional_cor(x, y, &cols[z], &rows[0], group),
                    conditional_cor(x, y, &cols[z], &rows[1], group),
                ) else {
                    continue;
                };
                let shrink = c0.abs() <= 0.7 * r0.abs() && c1.abs() <= 0.7 * r1.abs();
                let reversal = c0 * r0 < 0. && c1 * r1 < 0.;
                if shrink || reversal {
                    let kind = if group {
                        "group"
                    } else if time_indexes.contains(&z) {
                        "time"
                    } else {
                        "third_column"
                    };
                    alternatives.push(json!({"column":names[z],"kind":kind,"adjusted":[c0,c1],
                                             "reversal":reversal}));
                }
            }
            replicated.push(json!({"columns":[&names[a],&names[b]],"correlation":full,
                                   "split_correlations":[r0,r1],"alternative_explanations":alternatives}));
        }
    }
    Ok(
        json!({"columns":columns,"one_column_keys":one_column_keys,"two_column_keys":joint_keys,
              "group_codes":group_codes.iter().map(|&i| &names[i]).collect::<Vec<_>>(),
              "time_indexes":time_indexes.iter().map(|&i| &names[i]).collect::<Vec<_>>(),
              "replicated_associations":replicated}),
    )
}
