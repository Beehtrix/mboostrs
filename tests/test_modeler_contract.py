"""Judgment schemas, measured edits, and provider audit boundaries."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import mboostrs as mb


def client(reply, usage=None):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: {"choices": [{"message": {"content": reply}}], "usage": usage})))


def test_client_usage_and_invalid_reply_are_audited():
    judge = mb.agent.LLMJudge(client=client("not JSON", {"total_tokens": 37}), max_calls=1)
    with pytest.raises(ValueError, match="JSON"):
        judge({"evidence_id": "abc"})
    assert judge.tokens_used == 37
    assert judge.calls[0]["status"] == "failed"
    assert judge.calls[0]["reply_sha256"]
    assert judge.calls[0]["evidence_id"] == "abc"
    with pytest.raises(RuntimeError, match="budget"):
        judge({})
    assert len(judge.calls) == 1


@pytest.mark.parametrize("usage", [None, {"total_tokens": 100}])
def test_token_budget_stops_when_exhausted_or_unmeasurable(usage):
    judge = mb.agent.LLMJudge(client=client("{}", usage), max_total_tokens=100)
    judge({})
    with pytest.raises(RuntimeError, match="token budget"):
        judge({})
    assert len(judge.calls) == 1


def frame():
    rng = np.random.default_rng(81)
    x = rng.uniform(-1, 1, 80)
    return {"x": x, "z": rng.normal(size=80), "y": x + rng.normal(scale=0.1, size=80)}


def test_causal_interview_uses_design_prompt_not_predictive_edit_prompt():
    messages = []

    def send(**kwargs):
        messages.extend(kwargs["messages"])
        return {"choices": [{"message": {"content": "{}"}}]}

    supplied = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=send)))
    mb.agent.elicit_causal_spec(frame(), mb.agent.LLMJudge(client=supplied))
    assert "eliciting a causal analysis design" in messages[0]["content"]
    assert json.loads(messages[1]["content"])["purpose"] == "causal_design"


