"""Helpers for AI agents that use mboostrs.

The usage guide and the API cards an agent reads before it fits a model, the
prompts and calls that ask a language model to describe a fit, and the
language-model judge with the causal design it can elicit.
"""

from __future__ import annotations

from mboostrs.agent_docs import agent_guide, install_skill
from mboostrs.api_card import api_card
from mboostrs.explain import llm_describe, llm_explain_prompt
from mboostrs.modeler import (
    Assumption,
    AssumptionLedger,
    CausalDraft,
    LLMJudge,
    elicit_causal_spec,
)

__all__ = [
    "agent_guide",
    "install_skill",
    "api_card",
    "llm_describe",
    "llm_explain_prompt",
    "LLMJudge",
    "elicit_causal_spec",
    "CausalDraft",
    "Assumption",
    "AssumptionLedger",
]
