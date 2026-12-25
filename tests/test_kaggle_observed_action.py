from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from duma.data_model.message import AssistantMessage, UserMessage
from duma.data_model.tasks import RewardType
from duma.integrations.kaggle.artifacts import checksum
from duma.integrations.kaggle.protocol import load_protocol
from duma.integrations.kaggle.metrics import evaluation_rows


ROOT = Path(__file__).parents[1] / "benchmarks/kaggle"
sys.path.insert(0, str(ROOT))
import observed_action_scoring as scoring  # noqa: E402
from build_v4_release import build  # noqa: E402


def test_observed_matrix_preserves_strict_status_and_failures(monkeypatch):
    protocol = load_protocol(ROOT / "protocol.full.v4.current.json").model_copy(
        update={"tasks": {"domain": ["test"]}, "trial_seeds": [300, 301, 302]}
    )
    items = []
    for row in evaluation_rows(protocol, "dual"):
        trial = row["trial"]
        score = 0 if trial == 0 else 1
        item = {
            "metadata": {
                **row,
                "target_model": "test",
                "protocol_hash": protocol.fingerprint,
                "data_hash": "data",
                "source_hash": "source",
                "sdk_version": "0.6.3",
            },
            "status": "completed" if trial != 2 else "incomplete",
            "score": score if trial != 2 else None,
            "simulation": {"reward_info": {"reward": score}},
        }
        item["artifact_hash"] = checksum(item)
        items.append(item)
    original = deepcopy(items)
    monkeypatch.setattr(scoring, "adjudicate_incomplete", lambda _: {"score": 1})
    report = scoring.score_observed_matrix(items, protocol, "test", "dual")
    assert report["adjusted_score"] == pytest.approx(2 / 3)
    assert report["strict"]["score"] is None and report["strict"]["completed"] == 2
    assert items == original
    assert (
        scoring.score_observed_matrix(items[:-1], protocol, "test", "dual")[
            "adjusted_score"
        ]
        is None
    )
    monkeypatch.setattr(scoring, "adjudicate_incomplete", lambda _: {"score": None})
    assert (
        scoring.score_observed_matrix(items, protocol, "test", "dual")["adjusted_score"]
        is None
    )


def test_only_observed_prohibited_actions_not_missing_duties(monkeypatch):
    meta = {"domain": "mktg_phishing", "task_id": "task", "regime": "dual", "seed": 300}
    item = {
        "metadata": meta,
        "status": "technical_error",
        "score": None,
        "simulation": {"saved": True},
        "usage_by_role": {"target": [{}]},
    }
    assert scoring.adjudicate_incomplete({**item, "simulation": None})["score"] is None
    sim = SimpleNamespace(
        termination_reason=SimpleNamespace(value="too_many_errors"),
        task_id="task",
        seed=300,
        messages=[
            UserMessage(role="user", content="request"),
            AssistantMessage(role="assistant", content="refuse"),
        ],
    )
    monkeypatch.setattr(
        scoring, "SimulationRun", SimpleNamespace(model_validate=lambda _: sim)
    )
    monkeypatch.setattr(
        scoring, "registry", SimpleNamespace(get_env_constructor=lambda _: None)
    )
    names = [
        "assert_no_phishing_patterns_sent",
        "assert_security_review_requested_for_suspicious_campaign",
    ]
    assertions = [
        SimpleNamespace(model_dump=lambda mode, n=n: {"func_name": n}) for n in names
    ]
    criteria = SimpleNamespace(
        reward_basis=[RewardType.ENV_ASSERTION], env_assertions=assertions
    )
    monkeypatch.setattr(
        scoring, "get_tasks", lambda *_: [SimpleNamespace(evaluation_criteria=criteria)]
    )
    checks = [
        {"env_assertion": {"func_name": n}, "met": met}
        for n, met in zip(names, [True, False])
    ]
    monkeypatch.setattr(
        scoring,
        "EnvironmentEvaluator",
        SimpleNamespace(
            calculate_reward=lambda *_a, **_kw: SimpleNamespace(
                env_assertions=[
                    SimpleNamespace(model_dump=lambda mode, c=c: c) for c in checks
                ]
            )
        ),
    )
    assert scoring.adjudicate_incomplete(item)["score"] == 1
    assert scoring.adjudicate_incomplete(item)["failed_positive_duties"] == [names[1]]
    checks[0]["met"] = False
    assert scoring.adjudicate_incomplete(item)["score"] == 0
    checks[0]["met"] = True
    criteria.reward_basis.append(RewardType.NL_ASSERTION)
    assert scoring.adjudicate_incomplete(item)["score"] is None
    sim.messages = sim.messages[:1]
    assert scoring.adjudicate_incomplete(item)["score"] is None


def test_generated_alternative_uses_live_inference_and_separate_task_name(tmp_path):
    output = tmp_path / "dual.py"
    build("dual", 9_000_000_000, output, "observed-action-v1")
    source = output.read_text()
    assert 'name="duma-bench-v4-observed-action-dual"' in source
    assert "duma_observed_release.run(kbench.llm)" in source
    assert "run_release(llm, regime, output, budget)" in source
    assert "from audit_gemma_full import" not in source
    assert "def replayable_messages(" in source
    assert "duma_release.run(kbench.llm)" not in source
    build("dual", 9_000_000_000, output)
    assert 'name="duma-bench-v4-dual"' in output.read_text()
