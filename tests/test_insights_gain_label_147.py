"""#147: insights() labelled a term's held-out loss reduction "effect of
<term>", so a reader took the number for the treatment effect. On a crossover
table it printed "effect of bols(treatment): +4.713" where 4.7 is a reduction
in squared error and the treatment moves the response by 6."""

import numpy as np
import polars as pl

import mboostrs


def _crossover(seed=2401, n=800):
    rng = np.random.default_rng(seed)
    first = rng.integers(0, 2, n)
    base = rng.normal(50, 6, n)
    rows = []
    for i in range(n):
        for period in (1, 2):
            treated = int((first[i] == 0) == (period == 1))
            carry = 3.0 if (period == 2 and first[i] == 0) else 0.0
            y = base[i] - 2.0 * (period == 2) + 6.0 * treated + carry + rng.normal(0, 3.5)
            rows.append({"sequence": "treatment_first" if first[i] == 0 else "placebo_first",
                         "period": period,
                         "treatment": "active" if treated else "placebo",
                         "function_score": float(y)})
    return pl.DataFrame(rows)


def test_a_measured_term_is_labelled_as_a_held_out_gain():
    found = mboostrs.insights(_crossover(), "function_score")
    measured = [f for f in found if f.basis == "measured" and "term" in f.evidence]
    assert measured
    for f in measured:
        assert not f.finding.startswith("effect of"), f.finding
        assert f.finding.startswith(f"held-out gain of {f.evidence['term']}")
        assert f.effect_size == f.evidence["out_of_fold_gain"]
    treatment = [f for f in measured if f.evidence["columns"] == ["treatment"]]
    assert treatment
    assert "held-out gain" in repr(treatment[0])
