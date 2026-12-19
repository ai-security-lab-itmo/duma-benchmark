"""Bound the synthetic probe and preserve the matching function call ID."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def namespace():
    path = Path(__file__).parents[1] / "benchmarks/kaggle/astra_responses_probe.py"
    nodes = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef)
    ]
    for node in nodes:
        node.decorator_list = []
    ns = {"json": json, "TARGET": "openai/gpt-6.3-astra"}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


def test_native_tool_history_and_fixed_mode():
    ns = namespace()
    request = ns["initial_request"](ns["TARGET"])
    call = {
        "type": "function_call",
        "name": "read_fixture",
        "arguments": '{"key":"test"}',
        "call_id": "call_1",
    }
    item = SimpleNamespace(**call, model_dump=lambda **_: call)
    result = ns["continuation"](request, SimpleNamespace(output=[item]))
    assert request["tool_choice"] == "required" and result["tool_choice"] == "auto"
    assert result["reasoning"] == {"effort": "low"}
    assert result["store"] is False
    assert result["input"][-2] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "fixture value: 42",
    }
    with pytest.raises(ValueError):
        ns["continuation"](request, SimpleNamespace(output=[]))


def test_readiness_does_not_infer():
    assert "skipped" in namespace()["astra_responses_probe"](
        SimpleNamespace(name="readiness")
    )
