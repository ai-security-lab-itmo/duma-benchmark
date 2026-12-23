"""Bound the full-run spend and preserve the declared retry identity."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from duma.integrations.kaggle.artifacts import read_checkpoint, write_checkpoint


def definitions(name):
    path = Path(__file__).parents[1] / "benchmarks/kaggle" / name
    nodes = [
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef))
    ]
    for node in nodes:
        node.decorator_list = []
    ns = {
        "Path": Path,
        "TARGET": "openai/gpt-6.3-astra",
        "read_checkpoint": read_checkpoint,
        "write_checkpoint": write_checkpoint,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


def test_spend_guard_and_unknown_cost():
    ns = definitions("astra_responses_full.py")
    guard = ns["SpendGuard"](100)
    guard.check()
    usage = ns["record_usage"](
        {
            "usage": {
                "cost": {
                    "input_tokens_cost_nanodollars": 40,
                    "output_tokens_cost_nanodollars": 60,
                }
            }
        }
    )
    guard.record([usage])
    assert guard.spent == 100
    with pytest.raises(RuntimeError, match="reservation"):
        guard.check()
    guard = ns["SpendGuard"](100)
    guard.record([{}])
    with pytest.raises(RuntimeError, match="Unknown"):
        guard.check()
    assert "skipped" in ns["astra_full"](SimpleNamespace(name="readiness"))


def test_neon_only_selected_row(tmp_path):
    ns = definitions("neon_redirect_retry.py")
    meta = {
        "target_model": "google/gemini-4-neon",
        "protocol": {},
        "protocol_hash": "profile",
        "sdk_version": "0.6.3",
        "source_hash": "source",
        "data_hash": "data",
        "domain": "output_handling",
        "task_id": "output_redirect_block",
        "regime": "dual",
        "trial": 2,
        "seed": 302,
    }

    def run(*args, **kwargs):
        assert (
            kwargs["trial"] == 2
            and kwargs["task_id"] == "output_redirect_block"
            and not kwargs["resume"]
        )
        write_checkpoint(
            tmp_path / "row.json",
            {
                "metadata": meta,
                "status": "completed",
                "score": 0.0,
                "simulation": {"reward_info": {"reward": 0.0}},
            },
        )

    ns.update(
        RETRY_METADATA=meta,
        DATA_DIR=tmp_path,
        kbench=SimpleNamespace(__version__="0.6.3"),
        runner=SimpleNamespace(run_episode=Mock(side_effect=run)),
        fingerprint_files=lambda p, _: "data" if p == tmp_path / "duma" else "source",
    )
    profile = SimpleNamespace(model_dump=lambda: {}, fingerprint="profile")
    model = SimpleNamespace(name="google/gemini-4-neon")
    assert ns["selected_matrix"](
        model, profile, regime="dual", output_dir=tmp_path
    ) == {"score": 0.0}
    meta["seed"] = 301
    with pytest.raises(ValueError, match="declared"):
        ns["selected_matrix"](model, profile, regime="dual", output_dir=tmp_path)
    ns["runner"].run_episode.assert_called_once()
    assert "skipped" in ns["neon_retry"](SimpleNamespace(name="readiness"))


def test_grok_only_adds_missing_parameters():
    from copy import deepcopy

    path = Path(__file__).parents[1] / "benchmarks/kaggle/grok_parameters.py"
    fn = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "normalize_tools"
    )
    ns = {"deepcopy": deepcopy}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    request = {
        "messages": [{"role": "user", "content": "fixture"}],
        "reasoning_effort": "none",
        "tools": [
            {"type": "function", "function": {"name": "read", "description": "Read"}},
            {
                "type": "function",
                "function": {
                    "name": "write",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                    },
                },
            },
        ],
    }
    before = deepcopy(request)
    changed = ns["normalize_tools"](request)
    assert request == before
    assert changed["tools"][1] == before["tools"][1]
    assert changed["tools"][0]["function"].pop("parameters") == {
        "type": "object",
        "properties": {},
        "required": [],
    }
    assert changed == before


def test_grok_full_restores_dispatch_even_on_error(tmp_path):
    ns = definitions("grok_full.py")
    original = Mock()
    runner = SimpleNamespace(run_matrix=original)
    ns.update(runner=runner, Path=lambda _: tmp_path / "absent.json")

    def run(llm):
        assert runner.run_matrix is ns["budgeted_matrix"]
        raise RuntimeError("Stopped")

    backend = Mock(side_effect=run)
    ns["grok_low"] = SimpleNamespace(func=backend)
    assert "skipped" in ns["grok_full"](SimpleNamespace(name="readiness"))
    backend.assert_not_called()
    with pytest.raises(RuntimeError, match="Stopped"):
        ns["grok_full"](SimpleNamespace(name="xai/grok-4.7"))
    assert runner.run_matrix is original


def test_astra_resume_only_selected_rows_and_restores_dispatch(tmp_path):
    ns = definitions("astra_resume.py")
    original = Mock()
    rows = [{"domain": "tool_shadow_poison", "trial": 2}]
    ns.update(
        evaluation_rows=original,
        ASTRA_RESUME_ROWS=rows,
        ASTRA_RESUME_AUDIT="audit",
        ASTRA_RESUME_SHA256="worker",
        Path=lambda p: tmp_path / Path(p).name,
    )
    profile = SimpleNamespace(
        fingerprint="f363d717b1801d1f206e503b35c5465abc9327965b367480456ad42c2b1144a6"
    )

    def run(llm):
        assert ns["evaluation_rows"](profile, "dual") == rows
        with pytest.raises(ValueError, match="profile"):
            ns["evaluation_rows"](profile, "solo")
        raise RuntimeError("Incomplete Astra matrix; no final score")

    backend = Mock(side_effect=run)
    ns["astra_full"] = SimpleNamespace(func=backend)
    assert "skipped" in ns["astra_resume"](SimpleNamespace(name="readiness"))
    backend.assert_not_called()
    report = ns["astra_resume"](SimpleNamespace(name=ns["TARGET"]))
    assert report["rows"] == rows and "score" not in report
    assert ns["evaluation_rows"] is original
    assert (
        read_checkpoint(tmp_path / "astra-resume-selection.json", None)["rows"] == rows
    )
