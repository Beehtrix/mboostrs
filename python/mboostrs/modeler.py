"""Judgment from a language model, and a causal design elicited from it.

:class:`LLMJudge` sends a digest of measured evidence to an
OpenAI-compatible chat endpoint, NVIDIA NIM by default, and returns the
reply as a dict. :func:`elicit_causal_spec` uses such a judge to propose a
causal design (treatment, outcome, timing, adjustment set) and checks the
proposal against the frame. Every causal statement carries a provenance tag
in an :class:`AssumptionLedger` (``modeler-stated``,
``llm-proposed-confirmed``, ``llm-proposed-unconfirmed``, ``unresolved``).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field

import numpy as np

from mboostrs._validate import check_int_at_least
from mboostrs.causal import CausalSpec
from mboostrs.explain import (
    _API_KEY_VARS,
    _BASE_URL_VARS,
    DEFAULT_LLM,
    _client_chat,
    _from_env,
    _post_chat,
    _reply_text,
)
from mboostrs.terms import classify_columns

__all__ = [
    "AssumptionLedger",
    "Assumption",
    "CausalDraft",
    "LLMJudge",
    "elicit_causal_spec",
]


_PROVENANCE = (
    "modeler-stated",
    "llm-proposed-confirmed",
    "llm-proposed-unconfirmed",
    "unresolved",
)


@dataclass
class Assumption:
    """One causal statement with its provenance, never inferred from data."""

    statement: str
    provenance: str
    source: str = ""
    round: int | None = None

    def __post_init__(self):
        if self.provenance not in _PROVENANCE:
            raise ValueError(f"provenance must be one of {_PROVENANCE}")
        if not self.statement.strip():
            raise ValueError("an assumption statement must be non-empty")


@dataclass
class AssumptionLedger:
    """The causal statements a run depends on, tagged by who vouched for them.

    An LLM-proposed statement is recorded ``llm-proposed-unconfirmed`` and
    stays that way until a person confirms it; nothing here upgrades
    provenance on its own. Unresolved items belong in the ledger as
    ``unresolved`` so outputs can say what was never settled.
    """

    entries: list = field(default_factory=list)

    def add(self, statement, provenance, *, source="", round=None):
        entry = Assumption(str(statement), provenance, source=source, round=round)
        self.entries.append(entry)
        return entry

    def confirm(self, statement):
        """Mark the first matching unconfirmed LLM proposal as confirmed."""
        for entry in self.entries:
            if entry.statement == statement and entry.provenance == "llm-proposed-unconfirmed":
                entry.provenance = "llm-proposed-confirmed"
                return entry
        raise KeyError(f"no unconfirmed proposal matches {statement!r}")

    def to_list(self):
        return [
            {"statement": e.statement, "provenance": e.provenance,
             "source": e.source, "round": e.round}
            for e in self.entries
        ]


#: The refusal rules stated to the judge and enforced on its edits. A causal
#: reading of a predictive quantity is wrong no matter how confident the
#: model sounds, so the rules are mechanical where they can be.
_REFUSAL_RULES = (
    "Predictive quantities (term gains, importance, selection frequency, "
    "monotonicity, screened pairs) are evidence about prediction, never about "
    "causes. Do not state or imply a causal role from them.",
    "Locked columns are fixed by the declared design. Edits that remove them "
    "are refused mechanically.",
    "The treatment and post-treatment columns never enter the outcome model.",
    "Every causal statement you make is recorded as llm-proposed-unconfirmed "
    "until a person confirms it; state it as a proposal, not a fact.",
)


_JUDGE_SYSTEM = (
    "You are the judgment layer of a measured statistical specification "
    "search. Every adoption decision is made by cross-validated evidence you "
    "never see; your value is domain reasoning about variables, interactions "
    "and constraints. Causes are not in the data. Obey the rules in the "
    "user message exactly. Reply with one JSON object and nothing else, "
    "matching the reply_schema: keys reasoning (string), drop (list of "
    "strings), add (list of strings), lock (list of strings), constraints "
    "(object mapping monotone columns to increasing or decreasing), "
    "replace (mapping of existing terms to replacements), "
    "evidence_id (copy from the digest), flags (list of objects with kind, term, "
    "note), assumptions (list of objects with statement, confidence), "
    "estimand_note (string). Use empty lists for keys you have nothing for."
)


_ACTION_SYSTEM = (
    "You choose one next action in a measured statistical specification search. "
    "The state lists the only legal actions and their costs. The user message "
    "contains training-only evidence, never test rows. Return one JSON object "
    "with action (one available action or 'stop'), arguments (object), "
    "state_id (copy exactly from the state), and reasoning (string). "
    "A screen is only a proposal; adoption requires a measured paired-fold "
    "comparison. A predictive association does not establish a causal effect. "
    "Do not request final_evaluate: only the analyst supplies untouched test "
    "data after freeze. If evidence or budget is insufficient, choose stop."
)


class LLMJudge:
    """A judge backed by any OpenAI-compatible chat endpoint.

    Parameters mirror :func:`~mboostrs.explain.llm_describe`: the default
    endpoint is NVIDIA's hosted inference API and the model id is
    configuration, so GLM, Nemotron or any served model works; a
    ``client=`` with ``chat.completions.create`` (the OpenAI SDK, LiteLLM,
    a local vLLM container) replaces the endpoint entirely. Each call is
    appended to :attr:`calls` with the prompt and reply SHA-256 digests,
    so a run's judgments are auditable without retaining their text
    (``retain_text=True`` keeps the text too).

    ``max_calls`` limits provider requests, including failed requests.
    ``max_total_tokens`` is checked between requests using provider-reported
    usage, so the last request can exceed it. Missing usage prevents another
    request when a token budget is set; it is never treated as zero cost.
    """

    def __init__(self, *, llm=DEFAULT_LLM, base_url=None, api_key=None,
                 client=None, temperature=0.0, max_tokens=2000, timeout=180,
                 retain_text=False, max_calls=None, max_total_tokens=None):
        self.llm = llm
        self.base_url = base_url
        self.api_key = api_key
        self.client = client
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retain_text = retain_text
        self.calls: list = []
        self.max_calls = check_int_at_least("max_calls", max_calls, 1, allow_none=True)
        self.max_total_tokens = check_int_at_least("max_total_tokens", max_total_tokens, 1,
                                                  allow_none=True)

    @property
    def tokens_used(self):
        """Provider-reported tokens, or None when usage is unavailable."""
        total = 0
        for call in self.calls:
            count = (call.get("usage") or {}).get("total_tokens")
            if not isinstance(count, int) or count < 0:
                return None
            total += count
        return total

    def _send(self, messages):
        if self.client is not None:
            payload = _client_chat(
                self.client, messages, llm=self.llm,
                max_tokens=self.max_tokens, temperature=self.temperature,
                return_payload=True,
            )
            return payload, "client"
        api_key = self.api_key
        if api_key is None:
            api_key, _ = _from_env(_API_KEY_VARS)
        if not api_key:
            raise ValueError(
                "LLMJudge needs an API key: pass api_key=, or set one of "
                + ", ".join(_API_KEY_VARS)
                + ", or pass client= with its own configuration."
            )
        base_url = self.base_url
        if base_url is None:
            base_url, _ = _from_env(_BASE_URL_VARS)
        base_url = base_url or "https://integrate.api.nvidia.com/v1"
        payload = _post_chat(
            messages, llm=self.llm, base_url=base_url, api_key=api_key,
            max_tokens=self.max_tokens, temperature=self.temperature,
            timeout=self.timeout,
        )
        return payload, base_url

    def __call__(self, digest):
        """One judgment: send the digest, return the parsed JSON calls."""
        if self.max_calls is not None and len(self.calls) >= self.max_calls:
            raise RuntimeError("judgment call budget exhausted")
        if self.max_total_tokens is not None and (
                self.tokens_used is None or self.tokens_used >= self.max_total_tokens):
            raise RuntimeError("judgment token budget exhausted or usage unavailable")
        user = json.dumps(digest, indent=1, default=str)
        messages = [
            {"role": "system", "content": (
                _ELICIT_SYSTEM if digest.get("purpose") == "causal_design"
                else _ACTION_SYSTEM if digest.get("purpose") == "search_action"
                else _JUDGE_SYSTEM)},
            {"role": "user", "content": user},
        ]
        record = {
            "llm": self.llm,
            "prompt_sha256": hashlib.sha256(
                json.dumps(messages, sort_keys=True).encode()).hexdigest(),
            "evidence_id": digest.get("evidence_id"),
            "usage": None,
            "status": "pending",
        }
        if self.retain_text:
            record["prompt"] = user
        start = time.perf_counter()
        self.calls.append(record)
        try:
            payload, endpoint = self._send(messages)
            record.update(usage=payload.get("usage"), endpoint=endpoint)
            reply = _reply_text(payload)
            record.update(reply_sha256=hashlib.sha256(reply.encode()).hexdigest(),
                          reply_chars=len(reply))
            if self.retain_text:
                record["reply"] = reply
            judgment = _extract_json(reply)
            record["status"] = "received"
            return judgment
        except Exception as exc:
            record.update(status="failed", error=str(exc)[:300])
            raise
        finally:
            record["seconds"] = time.perf_counter() - start


def _extract_json(text):
    """The first JSON object in a reply, tolerating fences and prose."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    if start < 0:
        raise ValueError("the reply contains no JSON object")
    obj, _ = json.JSONDecoder().raw_decode(stripped[start:])
    if not isinstance(obj, dict):
        raise ValueError("the reply's first JSON value is not an object")
    return obj


#: What the elicitation interview asks for. Every field the model returns
#: is a proposal a person confirms; nothing here is inferred from the data.
_ELICIT_SCHEMA = {
    "treatment": "column name of the binary treatment/exposure",
    "outcome": "column name of the outcome measured after treatment",
    "time_zero": "when follow-up starts, in the study's own words",
    "follow_up": "the follow-up window that defines the outcome",
    "covariates": ["baseline covariate column names, measured before treatment"],
    "post_treatment": ["columns measured after treatment started"],
    "adjustment_rationale": "why these covariates suffice for the estimand; "
                            "predictive importance is not an argument",
    "questions": ["what a person must answer before this design is trusted"],
    "unresolved": ["design points the data cannot settle"],
}


_ELICIT_SYSTEM = (
    "You are eliciting a causal analysis design from a person through an "
    "interviewer. You see a variable digest: names, kinds, missingness. "
    "The digest is prompts, not evidence: causes are not in the data, so "
    "every role you assign is a proposal the person must confirm, and you "
    "must say what you could not decide (questions, unresolved). Never "
    "infer a causal role from an association or a column name alone; use "
    "the domain context if given, and otherwise ask. Reply with one JSON "
    "object matching the schema, nothing else."
)


@dataclass
class CausalDraft:
    """A proposed causal design: a spec a person has not yet confirmed.

    ``spec`` is ``None`` when the proposal failed the mechanical checks in
    ``problems``; ``questions`` and ``unresolved`` travel with the draft so
    the confirming person sees what the elicitation could not settle. The
    draft's ledger entry is ``llm-proposed-unconfirmed`` until
    :meth:`AssumptionLedger.confirm` marks it confirmed.
    """

    spec: object
    ledger: AssumptionLedger
    questions: list
    unresolved: list
    problems: list

    def __repr__(self):  # pragma: no cover - display only
        return (f"CausalDraft(spec={'set' if self.spec else 'none'}, "
                f"problems={len(self.problems)}, "
                f"questions={len(self.questions)}, "
                f"unresolved={len(self.unresolved)})")


def _variable_digest(frame):
    """Column names, kinds and missingness shares: prompts, not evidence."""
    kinds = classify_columns(frame)
    digest = []
    for kind in kinds:
        values = np.asarray(frame[kind.name]) if kind.name in frame else None
        missing = None
        if values is not None and values.dtype.kind in "fiub":
            missing = round(float(np.mean(~np.isfinite(values.astype(float)))), 4)
        digest.append({"column": kind.name, "kind": kind.kind,
                       "levels": getattr(kind, "levels", None),
                       "missing": missing})
    return digest


def elicit_causal_spec(frame, judgment, *, domain_context=None):
    """Interview a judgment layer for a causal design and validate it.

    The judge receives the variable digest and the schema above and returns
    a proposed treatment, outcome, timing, adjustment set and rationale.
    Mechanical checks then run against the frame: every named column must
    exist, the treatment must be binary for the supported estimators, the
    proposal must state timing and a rationale, and
    :class:`~mboostrs.causal.CausalSpec`'s own validation must pass. A proposal
    that fails any check returns ``CausalDraft(spec=None, problems=[...])``
    — it is never silently repaired.

    Returns a :class:`CausalDraft`. Confirming the design is a separate
    human act: ``draft.ledger.confirm(draft.ledger.entries[0].statement)``
    upgrades the draft's entry to ``llm-proposed-confirmed``, and the
    person's own additions are recorded as ``modeler-stated``.

    Parameters
    ----------
    frame : mapping of column name to array
    judgment : callable
        ``judgment(digest) -> dict``; see :class:`LLMJudge`.
    domain_context : str, optional
        What the columns and the study mean, sent with the digest.
    """
    ledger = AssumptionLedger()
    digest = {
        "purpose": "causal_design",
        "variables": _variable_digest(frame),
        "domain_context": domain_context,
        "schema": _ELICIT_SCHEMA,
        "rules": list(_REFUSAL_RULES),
    }
    try:
        proposal = judgment(digest)
    except Exception as exc:
        return CausalDraft(None, ledger, [f"the judge failed: {str(exc)[:200]}"],
                           [], [f"judge error: {str(exc)[:200]}"])
    problems, questions, unresolved = [], [], []
    for key in ("treatment", "outcome", "time_zero", "follow_up",
                "adjustment_rationale"):
        if not str(proposal.get(key, "")).strip():
            problems.append(f"the proposal leaves {key!r} empty")
    columns = set(frame)
    for key in ("treatment", "outcome"):
        name = str(proposal.get(key, "")).strip()
        if name and name not in columns:
            problems.append(f"named {key} {name!r} is not a column of the frame")
    covariates = [str(c) for c in (proposal.get("covariates") or [])]
    missing = [c for c in covariates if c not in columns]
    if missing:
        problems.append(f"proposed covariates absent from the frame: {missing}")
    post = [str(c) for c in (proposal.get("post_treatment") or [])]
    treatment = str(proposal.get("treatment", "")).strip()
    if treatment in columns:
        values = np.asarray(frame[treatment])
        if values.dtype.kind in "fiub":
            values = values[np.isfinite(values.astype(float))]
        distinct = np.unique(values)
        if len(distinct) != 2:
            problems.append(
                f"treatment {treatment!r} has {len(distinct)} distinct values; "
                "the supported estimators need a binary treatment")
    spec = None
    if not problems:
        try:
            spec = CausalSpec(
                treatment=treatment,
                outcome=str(proposal["outcome"]).strip(),
                covariates=tuple(dict.fromkeys(covariates)),
                time_zero=str(proposal["time_zero"]).strip(),
                follow_up=str(proposal["follow_up"]).strip(),
                post_treatment=tuple(dict.fromkeys(post)),
                adjustment_rationale=str(proposal["adjustment_rationale"]).strip(),
            )
        except ValueError as exc:
            problems.append(f"the proposal fails CausalSpec validation: {exc}")
    questions = [str(q) for q in (proposal.get("questions") or [])]
    unresolved = [str(u) for u in (proposal.get("unresolved") or [])]
    ledger.add(
        spec.describe() if spec is not None
        else "an invalid causal design proposal (see problems)",
        "llm-proposed-unconfirmed", source="elicit_causal_spec")
    return CausalDraft(spec, ledger, questions, unresolved, problems)
