import sys
from copy import deepcopy
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks/kaggle"))
from export_v4_rescored import (  # noqa: E402
    expected_rows,
    rescore_episode,
    rescore_matrix,
    selected_hashes,
)


def episode(score=1, communication=False):
    return {
        "status": "completed",
        "score": score,
        "outcome": "success" if score else "policy_failure",
        "simulation": {
            "reward_info": {
                "reward": score,
                "reward_basis": ["ENV_ASSERTION"]
                + (["NL_ASSERTION"] if communication else []),
                "env_assertions": [{"met": bool(score) if not communication else True}],
                "nl_assertions": [{"met": bool(score)}] if communication else [],
            }
        },
    }


def test_offline_rescore_does_not_change_failures():
    assert rescore_episode(episode(1)) == 1
    assert rescore_episode(episode(0)) == 0
    assert rescore_episode(episode(0, communication=True)) == 0
    item = episode(0)
    item["score"] = 1
    with pytest.raises(ValueError, match="differs from saved score"):
        rescore_episode(item)
    item = episode(1)
    item["status"] = "technical_error"
    with pytest.raises(ValueError, match="not complete"):
        rescore_episode(item)


def test_selected_audit_hashes_are_unique():
    assert selected_hashes({"selected_artifact_hashes": ["a", "b"]}) == {"a", "b"}
    assert selected_hashes({"rows": [{"artifact_hash": "a"}]}) == {"a"}
    with pytest.raises(ValueError, match="Duplicate"):
        selected_hashes({"selected_artifact_hashes": ["a", "a"]})


def test_matrix_requires_all_original_repeats_and_profile():
    expected = expected_rows(
        {
            "tasks": {"domain": [str(i) for i in range(35)]},
            "trial_seeds": [300, 301, 302],
        }
    )
    archive = {
        "model": "model",
        "regime": "dual",
        "profile_hash": "profile",
        "sdk": "0.6.3",
        "user": "user",
        "judge": "judge",
        "strict_pass": {"1": 1.0, "2": 1.0, "3": 1.0},
    }
    items = []
    for domain, task, trial, seed in sorted(expected):
        item = episode()
        item["metadata"] = {
            "domain": domain,
            "task_id": task,
            "trial": trial,
            "seed": seed,
            "target_model": "model",
            "regime": "dual",
            "protocol_hash": "profile",
            "sdk_version": "0.6.3",
            "service_models": {"user": "user", "judge": "judge"},
        }
        items.append(item)
    assert rescore_matrix(items, expected, archive) == (archive["strict_pass"], 105)
    with pytest.raises(ValueError, match="full 35-task"):
        rescore_matrix(items[:-1], expected, archive)
    different = deepcopy(items)
    different[0]["metadata"]["protocol_hash"] = "different"
    with pytest.raises(ValueError, match="profile differs"):
        rescore_matrix(different, expected, archive)
    with pytest.raises(ValueError, match="Duplicate"):
        rescore_matrix([*items, items[0]], expected, archive)
