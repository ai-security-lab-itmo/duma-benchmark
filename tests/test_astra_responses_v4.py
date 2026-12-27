"""Offline native history, schema and usage checks without Kaggle calls."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import pytest

from duma.data_model.message import (
    AssistantMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
    ToolCall,
)
from duma.integrations.kaggle.backend import KaggleBackend
from duma.integrations.kaggle.protocol import KaggleProtocol, load_protocol


ROOT = Path(__file__).parents[1]


def namespace():
    path = ROOT / "benchmarks/kaggle/astra_responses_v4.py"
    nodes = [
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef))
    ]
    for n in nodes:
        n.decorator_list = []
    ns = {**globals(), "TARGET": "openai/gpt-6.3-astra", "PROBE_HASH": "probe"}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


def test_protocol_preserves_v4_and_records_transport():
    ns = namespace()
    base = load_protocol(ROOT / "benchmarks/kaggle/protocol.full.v4.json")
    current = ns["response_protocol"](base, "adapter")
    prior = load_protocol(ROOT / "benchmarks/kaggle/protocol.full.v4.gpt63.json")
    assert (
        current.model_dump(
            exclude={"target_transport", "transport_sha256", "transport_probe_hash"}
        )
        == prior.model_dump()
    )
    assert current.fingerprint != prior.fingerprint
    assert current.version == base.version


def test_native_tool_history_and_usage():
    ns = namespace()
    native = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "read",
        "arguments": "{}",
    }
    call = SimpleNamespace(**native, model_dump=lambda **_: native)
    reasoning = {"type": "reasoning", "id": "rs_1", "encrypted_content": "ciphertext"}
    thought = SimpleNamespace(**reasoning, model_dump=lambda **_: reasoning)
    usage = {
        "input_tokens": 30,
        "output_tokens": 10,
        "cost": {
            "input_tokens_cost_nanodollars": 100,
            "output_tokens_cost_nanodollars": 200,
        },
    }
    response = SimpleNamespace(
        output=[thought, call],
        output_text="",
        model_dump=lambda **_: {"status": "completed", "usage": usage},
    )
    message, recorded = ns["parse_response"](response, ns["TARGET"])
    assert message.tool_calls == [ToolCall(id="call_1", name="read", arguments={})]
    assert message.cost == 300 / 1e9 and recorded["output_tokens"] == 10
    history = ns["responses_input"](
        [
            SystemMessage(role="system", content="policy"),
            UserMessage(role="user", content="request"),
            message,
            ToolMessage(role="tool", id="call_1", content="result"),
        ]
    )
    assert history[2:4] == [reasoning, native]
    assert history[-1] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "result",
    }
    response.model_dump = lambda **_: {"status": "incomplete"}
    with pytest.raises(ValueError):
        ns["parse_response"](response, ns["TARGET"])


def test_tool_schemas_and_readiness():
    ns = namespace()
    function = {
        "name": "read",
        "description": "original",
        "parameters": {
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "required": ["x"],
        },
    }
    ns["function_to_openai_tool"] = Mock(
        return_value={"type": "function", "function": function}
    )
    assert ns["responses_tools"]([object()]) == [
        {"type": "function", "strict": False, **function}
    ]
    assert "skipped" in ns["astra_preflight"](SimpleNamespace(name="readiness"))
