"""Keep analysis, response reveal, and assessment separated in the AgentCore trial."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benches import bench_agentcore_workflows as study


def _event(text):
    return {"stream": [{"result": {"content": [{"type": "text", "text": text}], "isError": False}}]}


def test_agentcore_session_reveals_only_the_response_and_enforces_budget(tmp_path):
    directory = tmp_path / "fixtures"
    study.prepare(directory, 11)
    case = directory / "case-1"
    state = tmp_path / "stock.json"
    client = Mock()
    client.start_code_interpreter_session.return_value = {"sessionId": "test-session"}
    client.invoke_code_interpreter.side_effect = [
        _event(json.dumps({"mboostrs": False, "stock_libraries": {"statsmodels": "test"}})),
        _event("files saved"), _event("analysis output"), _event("response saved"),
    ]
    study.start(client, SimpleNamespace(state=state, case=case, arm="stock",
                                        model="same-analyst", budget=1, wheel=None))
    initial = client.invoke_code_interpreter.call_args.kwargs["arguments"]["content"]
    assert {item["path"] for item in initial} == {"predictors.csv", "dictionary.json"}
    header = next(item["text"] for item in initial if item["path"] == "predictors.csv").splitlines()[0]
    assert "y" not in header.split(",")

    code = tmp_path / "analysis.py"
    code.write_text("print('analysis output')")
    assert study.perform(client, SimpleNamespace(state=state, action="call", code=code)) == 0
    assert study.perform(client, SimpleNamespace(state=state, action="reveal")) == 0
    after = client.invoke_code_interpreter.call_args.kwargs["arguments"]["content"]
    assert [item["path"] for item in after] == ["response.csv"]
    with pytest.raises(ValueError, match="tool budget"):
        study.perform(client, SimpleNamespace(state=state, action="call", code=code))
    assert study.perform(client, SimpleNamespace(state=state, action="stop")) == 0
    client.stop_code_interpreter_session.assert_called_once()
    recorded = json.loads(state.read_text())
    assert recorded["calls"] == 1 and recorded["tool_seconds"] >= 0
    assert recorded["finished"] >= recorded["started"]
