import sys
from pathlib import Path
from copy import deepcopy

import pytest

from duma.integrations.kaggle.artifacts import checksum
from duma.integrations.kaggle.metrics import evaluation_rows
from duma.integrations.kaggle.protocol import load_protocol

ROOT = Path(__file__).parents[1] / "benchmarks/kaggle"
sys.path.insert(0, str(ROOT))
import build_neon_release_resume as resume  # noqa: E402


def test_selection_preserves_every_completed_row(monkeypatch):
    profile = load_protocol(ROOT / "protocol.full.v4.current.json")
    rows = evaluation_rows(profile, "dual")
    items = []
    for i, row in enumerate(rows[:94]):
        item = {
            "metadata": {
                **row,
                "target_model": resume.TARGET,
                "protocol_hash": profile.fingerprint,
                "source_hash": "source",
                "data_hash": "data",
                "sdk_version": "0.6.3",
            },
            "status": "completed" if i < 93 else "technical_error",
            "score": 1 if i < 93 else None,
        }
        item["artifact_hash"] = checksum(item)
        items.append(item)
    prior = {
        "source_hash": "source",
        "data_hash": "data",
        "checkpoints": [{"artifact_hash": x["artifact_hash"]} for x in items],
    }
    prior["artifact_hash"] = checksum(prior)
    monkeypatch.setattr(resume, "AUDIT_HASH", prior["artifact_hash"])
    selection = resume.select(items, prior, profile)
    assert selection["pending"] == rows[93:]
    assert len(selection["preserved"]) == 93
    assert checksum(selection) == selection["artifact_hash"]
    assert {x["artifact_hash"] for x in selection["preserved"]} == {
        x["artifact_hash"] for x in items[:93]
    }
    with pytest.raises(ValueError, match="artifacts changed"):
        resume.select(items[1:], prior, profile)
    corrupted = deepcopy(items)
    corrupted[0]["metadata"]["target_model"] = "different"
    with pytest.raises(ValueError, match="identity changed"):
        resume.select(corrupted, prior, profile)
