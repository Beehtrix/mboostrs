"""Whole-search admission, failure accounting and usable budget fallbacks."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import mboostrs as mb
from mboostrs._workflow import BudgetExhausted, CostBudget, Workflow, call_fit


def data():
    rng = np.random.default_rng(74)
    x = rng.normal(size=90)
    return {"x": x, "z": rng.normal(size=90), "y": 1.2 * x + rng.normal(size=90)}


@pytest.mark.parametrize("fit_fn,formula", [(mb.gamboost, "y ~ bbs(x)"), (mb.glmboost, "y ~ x")])
def test_native_cv_batch_is_admitted_as_a_whole(fit_fn, formula):
    with Workflow(CostBudget(fits=5)) as workflow:
        fit = fit_fn(formula, data(), control=mb.boost_control(10))
        with pytest.raises(BudgetExhausted) as exc:
            fit.cvrisk(B=5, type="kfold")
        assert exc.value.reason == "fits"
        assert workflow.charges == 1
        assert len(workflow.events) == 1  # no fold was dispatched


def test_admitted_cv_batch_counts_its_folds():
    with Workflow(CostBudget(fits=6)) as workflow:
        fit = mb.gamboost("y ~ bols(x)", data(), control=mb.boost_control(10))
        fit.cvrisk(B=5, type="kfold")
        assert workflow.charges == 6
        assert [e["fit_charges"] for e in workflow.events] == [1, 5]


def test_failed_batch_keeps_its_charge_and_reports_uncertainty():
    def failed_batch():
        raise ValueError("one fold failed")

    with Workflow(CostBudget(fits=4)) as workflow:
        with pytest.raises(ValueError, match="fold failed"):
            call_fit(failed_batch, _fit_count=4)
        assert workflow.charges == 4
        assert workflow.events[0]["status"] == "failed"
        assert workflow.events[0]["actual_completed_fits"] is None
        with pytest.raises(BudgetExhausted):
            call_fit(lambda: pytest.fail("must not run"))


def test_context_is_restored_after_exception():
    with pytest.raises(ValueError):
        with Workflow(CostBudget(fits=1)) as workflow:
            call_fit(lambda: (_ for _ in ()).throw(ValueError("failed")))
    mb.glmboost("y ~ x", data(), control=mb.boost_control(10))
    assert workflow.charges == 1


def test_thread_scopes_do_not_share_fit_counters():
    def run(limit):
        with Workflow(CostBudget(fits=limit)) as workflow:
            for _ in range(limit):
                mb.glmboost("y ~ x", data(), control=mb.boost_control(5))
            return workflow.charges

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(run, [1, 3])) == [1, 3]


def test_reml_refit_is_charged():
    with Workflow(CostBudget(fits=2)) as workflow:
        fit = mb.gamboost("y ~ bols(x)", data(), control=mb.boost_control(10))
        mb.gam_refit(fit)
        assert workflow.charges == 2
        assert workflow.events[-1]["operation"] == "gam_refit_core"


def test_joint_lss_fit_and_cv_are_charged():
    with Workflow(CostBudget(fits=4)) as workflow:
        fit = mb.gamboostLSS({"mu": "y ~ bols(x)", "sigma": "y ~ bols(z)"}, data(),
                             families=mb.GaussianLSS(), control=mb.boost_control(5))
        fit.cvrisk(folds=mb.cv_weights(90, type="kfold", B=3), grid=[(2, 2), (5, 5)])
        assert workflow.charges == 4


def test_cv_failure_reports_the_request_that_could_not_be_admitted():
    with Workflow(CostBudget(fits=2)) as workflow:
        fit = mb.gamboost("y ~ bols(x)", data(), control=mb.boost_control(10))
        with pytest.raises(BudgetExhausted) as error:
            fit.cvrisk(B=5, type="kfold")
        assert error.value.requested_fit_charges == 5
        assert workflow.report()["blocked_request"] == {
            "operation": "cvrisk_gamboost_specs", "fit_charges": 5, "reason": "fits"}


