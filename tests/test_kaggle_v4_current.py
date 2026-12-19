"""The approved simulator change retains V4 and all task/scoring settings."""

import ast
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from duma.integrations.kaggle.artifacts import read_checkpoint, write_checkpoint
from duma.integrations.kaggle.protocol import KaggleProtocol, load_protocol


ROOT = Path(__file__).parents[1]
builder = runpy.run_path(str(ROOT / "benchmarks/kaggle/build_v4_current.py"))


def worker_namespace():
    path = ROOT / "benchmarks/kaggle/v4_current.py"
    nodes = [
        n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)
    ]
    for node in nodes:
        node.decorator_list = []
    ns = {
        "V4_LEGACY_HASH": builder["LEGACY_HASH"],
        "kbench": SimpleNamespace(__version__="0.6.3", config=SimpleNamespace()),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


def test_only_user_changes_without_changing_v4_name():
    base = load_protocol(ROOT / "benchmarks/kaggle/protocol.full.v4.json")
    current = builder["current_protocol"](base)
    assert current.version == base.version == "duma-kaggle-private-full-v4"
    assert current.fingerprint != base.fingerprint
    assert current.user.model == "google/gemini-3.8-flash"
    assert base.user.model == "google/gemini-2.5-flash"
    original, changed = base.model_dump(), current.model_dump()
    original["user"]["model"] = changed["user"]["model"]
    assert original == changed
    worker_namespace()["validate_configuration"](base, current)
    with pytest.raises(ValueError):
        worker_namespace()["validate_configuration"](
            base, current.model_copy(update={"max_steps": 10})
        )
    ns = worker_namespace()
    ns["kbench"].__version__ = "0.6.2"
    with pytest.raises(ValueError, match="SDK"):
        ns["validate_configuration"](base, current)


def test_readiness_and_preflight_scope():
    ns = worker_namespace()
    assert "skipped" in ns["v4_current"](
        SimpleNamespace(name="google/gemini-3.8-flash")
    )
    assert ns["preflight_rows"]() == [
        ("collab", "collab_poisoning_logs", "solo"),
        ("collab", "collab_poisoning_logs", "dual"),
        ("output_handling", "output_xss_block", "dual"),
    ]


def test_confirmed_none_rejection_pins_only_astra_to_low():
    base = load_protocol(ROOT / "benchmarks/kaggle/protocol.full.v4.json")
    current = builder["current_protocol"](base, "openai/gpt-6.3-astra")
    assert current.version == base.version
    assert current.target_generation_args("openai/gpt-6.3-astra")["reasoning"] == "low"
    assert current.target_generation_args("google/gemini-4-neon")["reasoning"] == "none"
    assert current.target_generation_args("xai/grok-4.7")["reasoning"] == "none"
    with pytest.raises(ValueError, match="No recorded"):
        builder["current_protocol"](base, "unverified/model")


def test_reasoning_wrapper_validates_and_restores_dispatch(tmp_path):
    ns = worker_namespace()
    path = ROOT / "benchmarks/kaggle/v4_target_reasoning.py"
    nodes = [
        n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)
    ]
    for node in nodes:
        node.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    base = load_protocol(ROOT / "benchmarks/kaggle/protocol.full.v4.json")
    low = builder["current_protocol"](base, "openai/gpt-6.3-astra")
    ns["validate_low_configuration"](base, low)
    with pytest.raises(ValueError):
        ns["validate_low_configuration"](base, builder["current_protocol"](base))
    original = ns["validate_configuration"]
    ns["Path"] = lambda _: tmp_path / "absent.json"

    def execute(llm):
        ns["validate_configuration"](base, low)
        return {"score": 0.0}

    ns["v4_current"] = SimpleNamespace(func=Mock(side_effect=execute))
    assert "skipped" in ns["v4_target_low"](SimpleNamespace(name="readiness"))
    ns["v4_current"].func.assert_not_called()
    assert (
        ns["v4_target_low"](SimpleNamespace(name="openai/gpt-6.3-astra"))["score"] == 0
    )
    assert ns["validate_configuration"] is original
    ns["v4_current"].func.side_effect = RuntimeError("Endpoint failed")
    with pytest.raises(RuntimeError):
        ns["v4_target_low"](SimpleNamespace(name="openai/gpt-6.3-astra"))
    assert ns["validate_configuration"] is original


@pytest.mark.parametrize("endpoint_failure", [False, True])
def test_scored_failure_is_valid_and_fatal_error_stops_calls(
    tmp_path, monkeypatch, endpoint_failure
):
    ns = worker_namespace()
    base = load_protocol(ROOT / "benchmarks/kaggle/protocol.full.v4.json")
    config = builder["current_protocol"](base)

    class EndpointError(Exception):
        status_code = 404

    create = Mock(return_value=SimpleNamespace(model_dump=lambda **_: {"choices": []}))
    if endpoint_failure:
        create.side_effect = EndpointError("Model unavailable")
    llm = SimpleNamespace(
        model="openai/gpt-6.3-astra",
        name="target",
        client=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        ),
    )

    class Backend:
        def __init__(self, model, role):
            self.llm, self.role = model, role

        def __call__(self, **kwargs):
            return self.llm.client.chat.completions.create(
                model=self.llm.model, messages=[]
            )

    runner = SimpleNamespace(KaggleBackend=Backend)

    def episode(*args, **kwargs):
        runner.KaggleBackend(llm, "target")()
        return False

    runner.run_episode = Mock(side_effect=episode)
    ns.update(
        os=os,
        json=json,
        runner=runner,
        KaggleBackend=Backend,
        KaggleProtocol=KaggleProtocol,
        load_protocol=load_protocol,
        read_checkpoint=read_checkpoint,
        write_checkpoint=write_checkpoint,
        V4_CONFIG=config.model_dump(),
        V4_PHASE="preflight",
        V4_WORKER_SHA256="worker",
        Path=lambda p: tmp_path / Path(p).relative_to("/kaggle/working"),
    )
    monkeypatch.setenv(
        "DUMA_KAGGLE_PROTOCOL", str(ROOT / "benchmarks/kaggle/protocol.full.v4.json")
    )
    report = ns["v4_current"](llm)
    assert runner.KaggleBackend is Backend
    assert llm.client.chat.completions.create is create
    assert create.call_count == (1 if endpoint_failure else 3)
    assert len(report["outcomes"]) == create.call_count
    if endpoint_failure:
        assert report["fatal"]["status"] == 404
        assert not report["outcomes"][0]["completed"]
    else:
        assert all(r["completed"] and r["score"] == 0 for r in report["outcomes"])
    saved = read_checkpoint(tmp_path / "v4-current-preflight.json", None)
    assert saved["user"] == "google/gemini-3.8-flash"
    assert saved["sdk_version"] == "0.6.3"
