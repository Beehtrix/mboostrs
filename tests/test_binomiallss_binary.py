"""BinomialLSS on 0/1 outcomes.

BinomialLSS has one parameter, the success probability on the logit scale,
and its negative gradient is ``y - p``. mboost's ``Binomial()`` boosts
``f = logit(p) / 2`` with the loss ``log(1 + exp(-2 y~ f)) / log(2)``, whose
negative gradient in ``f`` is ``2 (y - p) / log(2)``. Each step of
``Binomial()`` at step size ``nu'`` therefore moves ``logit(p)`` by
``4 nu' / log(2)`` times the learner's fit to ``y - p``, and both start at the
logit of the mean. With ``nu' = nu log(2) / 4`` the two fits choose the same
learner at every step and give the same probabilities. The equivalence needs
the gradient unscaled, so the comparison uses ``stabilization="none"``. ``Binomial()`` is
compared with R's mboost elsewhere, so this ties BinomialLSS on binary data to
that comparison.
"""

import numpy as np
import pytest

import mboostrs as mb


def _binary(seed=0, n=300):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, n)
    z = rng.normal(size=n)
    p = 1.0 / (1.0 + np.exp(-(0.5 + 1.2 * np.sin(x) + 0.6 * z)))
    y = (rng.uniform(size=n) < p).astype(float)
    return {"x": x, "z": z, "y": y}


@pytest.mark.parametrize("response_scale", ["auto", "none"])
def test_binomiallss_on_binary_outcomes_matches_binomial_at_the_equivalent_step(response_scale):
    data = _binary()
    formula = "y ~ bbs(x, df=4) + bols(z)"
    lss = mb.gamboostLSS({"mu": formula}, data, families=mb.BinomialLSS(stabilization="none"),
                         control=mb.boost_control(200, 0.1), response_scale=response_scale)
    one = mb.gamboost(formula, data, family=mb.Binomial(),
                      control=mb.boost_control(200, 0.1 * np.log(2) / 4))
    new = {"x": np.linspace(-2, 2, 25), "z": np.linspace(-1, 1, 25)}
    np.testing.assert_allclose(np.asarray(lss.predict(newdata=new, type="link")["mu"]),
                               2.0 * np.asarray(one.predict(new, type="link")), rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(lss.predict(newdata=new, type="response")["mu"]),
                               np.asarray(one.predict(new, type="response")), rtol=0, atol=1e-12)


def test_binomiallss_log_likelihood_on_binary_outcomes_is_the_bernoulli_one():
    data = _binary(seed=1, n=120)
    lss = mb.gamboostLSS({"mu": "y ~ bbs(x, df=4)"}, data, families=mb.BinomialLSS(),
                         control=mb.boost_control(60, 0.1))
    p = np.asarray(lss.predict(type="response")["mu"])
    y = data["y"]
    bernoulli = float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
    assert float(lss.logLik()) == pytest.approx(bernoulli, rel=1e-12)
    assert float(np.asarray(lss.risk())[-1]) == pytest.approx(-bernoulli, rel=1e-12)
