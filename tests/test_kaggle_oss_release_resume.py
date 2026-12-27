from copy import deepcopy
from pathlib import Path
import sys

import pytest

from duma.integrations.kaggle.artifacts import checksum
from duma.integrations.kaggle.metrics import evaluation_rows

ROOT = Path(__file__).parents[1] / "benchmarks/kaggle"
sys.path.insert(0, str(ROOT))
import build_oss_release_resume as resume  # noqa: E402


def test_preserves_completed_and_adjudicated_rows(monkeypatch):
    profile, _ = resume.profile_and_normalizer()
    rows = evaluation_rows(profile, "dual")
    pending = next(r for r in rows if resume.key(r) == resume.PENDING)
    adjudicated = [r for r in rows if r != pending][:3]
    items = []
    for row in rows:
        item = {
            "metadata": {
                **row,
                "target_model": resume.TARGET,
                "protocol_hash": profile.fingerprint,
                "source_hash": "source",
                "data_hash": "data",
                "sdk_version": "0.6.3",
            },
            "status": "technical_error"
            if row in adjudicated + [pending]
            else "completed",
        }
        item["artifact_hash"] = checksum(item)
        items.append(item)
    unresolved = next(
        i["artifact_hash"] for i in items if resume.key(i["metadata"]) == resume.PENDING
    )
    observed = {"strict": {"completed": 101}, "unresolved_artifacts": [unresolved]}
    prior = {
        "source_hash": "source",
        "data_hash": "data",
        "checkpoints": [{"artifact_hash": i["artifact_hash"]} for i in items],
        "observed_action": observed,
    }
    prior["artifact_hash"] = checksum(prior)
    monkeypatch.setattr(resume, "AUDIT_HASH", prior["artifact_hash"])
    monkeypatch.setattr(resume, "score_observed_matrix", lambda *_: observed)
    selected = resume.select(items, prior, profile)
    assert selected["pending"] == [pending]
    assert selected["superseded_artifact_hash"] == unresolved
    assert len(selected["preserved"]) == 104
    assert {x["artifact_hash"] for x in selected["preserved"]} == {
        i["artifact_hash"] for i in items if i["artifact_hash"] != unresolved
    }
    assert checksum(selected) == selected["artifact_hash"]
    with pytest.raises(ValueError, match="artifacts changed"):
        resume.select(items[:-1], prior, profile)
    corrupted = deepcopy(items)
    corrupted[0]["metadata"]["source_hash"] = "different"
    with pytest.raises(ValueError, match="identity changed"):
        resume.select(corrupted, prior, profile)
