"""The modeler loop: deterministic search, judgment seam, causal lane."""

from __future__ import annotations

import types

import numpy as np
import pytest

import mboostrs as mb
from mboostrs.modeler import _extract_json


def _predictive_frame(n=150, seed=4):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0, 10, n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    x4 = rng.uniform(-1, 1, n)
    y = 3.0 + np.sin(x1) + 0.8 * x2 + 0.0 * x3 + rng.normal(scale=0.3, size=n)
    return {"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y}


def _causal_frame(n=400, seed=7):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.uniform(0, 4, n)
    a = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.8 * x1)))).astype(float)
    y = 1.5 * a + np.sin(x2) + 0.7 * x1 + rng.normal(scale=0.4, size=n)
    mediator = 0.9 * a + rng.normal(scale=0.2, size=n)
    x3 = rng.normal(size=n)
    return {"x1": x1, "x2": x2, "x3": x3, "a": a, "mediator": mediator, "y": y}


def _causal_spec():
    return mb.causal.CausalSpec(
        treatment="a", outcome="y", covariates=("x1", "x2"),
        time_zero="admission", follow_up="30-day readmission",
        adjustment_rationale="x1 and x2 are measured at admission and cover "
        "the confounders the design names; nothing else pre-treatment was "
        "recorded.",
        post_treatment=("mediator",),
    )


class _StubClient:
    """An OpenAI-compatible client serving scripted replies, no network."""

    def __init__(self, replies):
        completions = types.SimpleNamespace(
            create=lambda **kwargs: {"choices": [
                {"message": {"content": replies.pop(0)}}]})
        self.chat = types.SimpleNamespace(completions=completions)


def _steps(result, step):
    return [s for s in result.transcript.steps if s["step"] == step]


def test_ledger_provenance_rules():
    ledger = mb.agent.AssumptionLedger()
    entry = ledger.add("exchangeability holds", "llm-proposed-unconfirmed")
    assert ledger.confirm("exchangeability holds") is entry
    with pytest.raises(KeyError):
        ledger.confirm("never proposed")
    with pytest.raises(ValueError):
        ledger.add("", "unresolved")
    with pytest.raises(ValueError):
        ledger.add("x", "invented-by-nobody")


def test_llm_judge_needs_key_or_client(monkeypatch):
    for name in ("MBOOSTRS_LLM_API_KEY", "NVIDIA_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    judge = mb.agent.LLMJudge()
    with pytest.raises(ValueError, match="API key"):
        judge({"round": 0})


def test_extract_json_tolerates_fences_and_prose():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert _extract_json('Sure! {"a": {"b": 2}} hope that helps') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        _extract_json("no object here")


def _elicit_reply(overrides=None, **patch):
    proposal = {
        "treatment": "a", "outcome": "y", "time_zero": "admission",
        "follow_up": "30-day readmission", "covariates": ["x1", "x2"],
        "post_treatment": ["mediator"], "adjustment_rationale":
        "x1 and x2 are measured at admission; the design names no other "
        "pre-treatment confounder.",
        "questions": ["was x3 measured before treatment?"],
        "unresolved": ["whether units interfere"],
    }
    proposal.update(overrides or {})
    import json
    return json.dumps(proposal)


def test_elicitation_drafts_a_confirmable_spec():
    judge = mb.agent.LLMJudge(client=_StubClient([_elicit_reply()]))
    draft = mb.agent.elicit_causal_spec(_causal_frame(), judge,
                                  domain_context="hospital cohort")
    assert draft.spec is not None and not draft.problems
    assert draft.spec.treatment == "a"
    assert draft.questions == ["was x3 measured before treatment?"]
    assert draft.unresolved == ["whether units interfere"]
    entry = draft.ledger.entries[0]
    assert entry.provenance == "llm-proposed-unconfirmed"
    draft.ledger.confirm(entry.statement)
    assert draft.ledger.entries[0].provenance == "llm-proposed-confirmed"


def test_elicitation_refuses_columns_outside_the_frame():
    judge = mb.agent.LLMJudge(client=_StubClient([
        _elicit_reply({"covariates": ["x1", "not_a_column"]})]))
    draft = mb.agent.elicit_causal_spec(_causal_frame(), judge)
    assert draft.spec is None
    assert any("absent from the frame" in p for p in draft.problems)


def test_elicitation_refuses_a_non_binary_treatment():
    judge = mb.agent.LLMJudge(client=_StubClient([_elicit_reply({"treatment": "x1"})]))
    draft = mb.agent.elicit_causal_spec(_causal_frame(), judge)
    assert draft.spec is None
    assert any("binary treatment" in p for p in draft.problems)


def test_elicitation_requires_a_rationale():
    judge = mb.agent.LLMJudge(client=_StubClient([
        _elicit_reply({"adjustment_rationale": ""})]))
    draft = mb.agent.elicit_causal_spec(_causal_frame(), judge)
    assert draft.spec is None
    assert any("adjustment_rationale" in p for p in draft.problems)


def test_elicitation_survives_a_failing_judge():
    judge = mb.agent.LLMJudge(client=_StubClient(["no JSON here"]))
    draft = mb.agent.elicit_causal_spec(_causal_frame(), judge)
    assert draft.spec is None and draft.problems


def _interaction_draw(repeat):
    """A training draw of the benchmark process whose mean is an interaction
    of u and v plus a linear effect of w."""
    from benches import bench_agent_search as search

    seed = 31000 + repeat * 101
    frame, _, _ = search.SCENARIOS["pure_interaction"].build(
        np.random.default_rng(seed), 400, np.random.default_rng(seed + 1))
    return frame


