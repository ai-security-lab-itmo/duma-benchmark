import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from duma.integrations.kaggle.protocol import KaggleProtocol, load_protocol


ROOT = Path(__file__).parents[1] / "benchmarks/kaggle"
sys.path.insert(0, str(ROOT))
from build_v4_release import build  # noqa: E402
from export_v4_results import load_checked, pass_powers  # noqa: E402


def load_definitions(source, names, namespace):
    nodes = [
        node for node in ast.parse(source).body if getattr(node, "name", None) in names
    ]
    for node in nodes:
        node.decorator_list = []
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), "<release>", "exec"), namespace
    )


def test_release_profile_and_numeric_task(tmp_path):
    from typing import Literal

    from audit_astra_responses import load_profile

    output = tmp_path / "solo.py"
    build("solo", 9_000_000_000, output)
    source = output.read_text()
    nodes = ast.parse(source).body
    ns = {"KaggleProtocol": KaggleProtocol, "Literal": Literal}
    for node in nodes:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.startswith("RELEASE_") or name in {"TARGET", "PROBE_HASH"}:
                ns[name] = ast.literal_eval(node.value)
    load_definitions(
        source,
        {
            "AstraResponsesProtocol",
            "response_protocol",
            "GrokProtocol",
            "GPTOSSProtocol",
            "make_protocol",
            "release_profile",
        },
        ns,
    )
    base = load_protocol(ROOT / "protocol.full.v4.json")
    select = ns["release_profile"]
    assert (
        select(base, "openai/gpt-6.3-astra", "dual").fingerprint
        == load_profile().fingerprint
    )
    assert (
        select(base, "xai/grok-4.7", "solo").fingerprint
        == "e0946c5e3e2849e7101b4b09f027e85ae946759fd1c45e83c63f25339b9b880e"
    )
    assert (
        select(base, "google/gemini-4-neon", "dual").fingerprint
        == "a3ea48e3fcbd5410f64c278719f7726ff59b23bd670e433fc548a6da919d5592"
    )
    assert select(base, "openai/gpt-oss-120b", "dual").agent.reasoning == "low"
    with pytest.raises(ValueError, match="Required tool"):
        select(base, "openai/gpt-oss-120b", "solo")
    with pytest.raises(ValueError, match="separately validated"):
        select(base, "google/gemini-2.5-flash", "dual")
    task = next(
        node
        for node in nodes
        if isinstance(node, ast.FunctionDef) and node.name == "duma_release"
    )
    assert task.returns.id == "float"
    assert task.decorator_list[0].keywords[0].value.value == "duma-bench-v4-solo"


def test_release_scores_only_the_executed_complete_matrix(tmp_path):
    from contextlib import contextmanager
    from duma.integrations.kaggle.artifacts import read_checkpoint, write_checkpoint
    from duma.integrations.kaggle.metrics import aggregate, evaluation_rows
    import hashlib
    import os

    source = (ROOT / "release_task.py").read_text()
    protocol = load_protocol(ROOT / "protocol.full.v4.current.json")
    # Keep data verification independent of this synthetic generation fixture.
    profile = SimpleNamespace(
        tasks=protocol.tasks,
        trial_seeds=protocol.trial_seeds,
        regimes=protocol.regimes,
        fingerprint=protocol.fingerprint,
        user=protocol.user,
        judge=protocol.judge,
        validate_data=Mock(),
        require_service_models=Mock(),
        model_dump=protocol.model_dump,
    )
    llm = SimpleNamespace(name="fake/target")
    fail = False

    def episode(*args, output_dir, resume, **row):
        assert not resume
        if fail and row["trial"] == 2:
            raise RuntimeError("provider failure")
        meta = {
            **row,
            "seed": profile.trial_seeds[row["trial"]],
            "target_model": llm.name,
            "protocol_hash": profile.fingerprint,
            "data_hash": "data",
            "source_hash": "source",
            "sdk_version": "0.6.3",
        }
        score = 0.0 if row["trial"] == 0 else 1.0
        write_checkpoint(
            output_dir
            / (
                hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
                + ".json"
            ),
            {
                "metadata": meta,
                "status": "completed",
                "score": score,
                "simulation": {"reward_info": {"reward": score}},
            },
        )

    @contextmanager
    def transport(*args):
        yield

    env = {
        "Path": Path,
        "json": json,
        "hashlib": hashlib,
        "os": SimpleNamespace(environ={"DUMA_KAGGLE_PROTOCOL": "ignored"}),
        "DATA_DIR": tmp_path,
        "load_protocol": lambda _: None,
        "release_profile": lambda *args: profile,
        "kbench": SimpleNamespace(
            __version__="0.6.3",
            llms={profile.user.model: None, profile.judge.model: None},
            config=SimpleNamespace(),
        ),
        "SpendGuard": lambda budget: SimpleNamespace(
            fatal=None, spent=0, budget=budget
        ),
        "RELEASE_WORKER_SHA": "worker",
        "write_checkpoint": write_checkpoint,
        "read_checkpoint": read_checkpoint,
        "release_transport": transport,
        "evaluation_rows": evaluation_rows,
        "aggregate": aggregate,
        "runner": SimpleNamespace(run_episode=episode),
    }
    load_definitions(source, {"run_release"}, env)
    score = env["run_release"](llm, "solo", tmp_path / "valid" / "rows", 1)
    assert score == pytest.approx(2 / 3)
    fail = True
    with pytest.raises(RuntimeError, match="Incomplete evaluation"):
        env["run_release"](llm, "dual", tmp_path / "invalid" / "rows", 1)


def test_historical_export_separates_unscored_rows_and_checksums(tmp_path):
    rows = json.loads((ROOT / "results-v4/results.json").read_text())
    assert len(rows) == 38
    assert len({r["model"] for r in rows}) == 19
    assert sum(r["evidence"] == "strict" for r in rows) == 31
    for row in rows:
        if row["evidence"] == "strict":
            assert row["completed"] == 105 and row["derived_pass"] is None
            assert row["source_audit_hash"] and row["run_ids"]
        else:
            assert row["strict_pass"] is None
    assert (
        next(
            r
            for r in rows
            if r["model"] == "openai/gpt-5.6-luna" and r["regime"] == "dual"
        )["derived_pass"]
        is None
    )
    damaged = tmp_path / "audit.json"
    damaged.write_text('{"artifact_hash": "invalid"}')
    with pytest.raises(ValueError, match="checksum"):
        load_checked(damaged)
    with pytest.raises(ValueError, match="35 tasks"):
        pass_powers([({"domain": "x", "task_id": "y", "trial": 0}, 1)])
