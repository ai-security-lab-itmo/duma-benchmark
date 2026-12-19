"""Availability probes do not substitute fixed services or execute tools."""

import ast
from pathlib import Path
from types import SimpleNamespace


def namespace():
    path = Path(__file__).parents[1] / "benchmarks/kaggle/catalog_service_probe.py"
    nodes = [
        n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)
    ]
    for node in nodes:
        node.decorator_list = []
    ns = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


def test_pinned_services_and_exactly_two_target_modes():
    cases = namespace()["diagnostic_cases"]("moonshotai/kimi-k3.1-pro")
    assert len(cases) == 4
    assert cases[0] == {
        "role": "user",
        "model": "google/gemini-2.5-flash",
        "reasoning": "none",
        "choice": None,
    }
    assert cases[1] == {
        "role": "judge",
        "model": "google/gemini-3-flash-preview",
        "reasoning": "low",
        "choice": None,
    }
    assert [c["choice"] for c in cases[2:]] == ["required", "auto"]
    assert all(c["reasoning"] == "none" for c in cases[2:])


def test_readiness_does_not_infer():
    assert "skipped" in namespace()["catalogue_probe"](
        SimpleNamespace(name="readiness")
    )
