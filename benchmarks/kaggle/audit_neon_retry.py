"""Re-audit the preserved Neon runs and merge only the declared technical row."""

import argparse
import json
from pathlib import Path

from loguru import logger

from audit_gptoss_full import select_retry
from audit_v4_current import audit_current
from duma.integrations.kaggle.artifacts import (
    checksum,
    read_checkpoint,
    write_checkpoint,
)
from duma.integrations.kaggle.metrics import aggregate
from duma.integrations.kaggle.protocol import load_protocol
from verify_results import verify_episode


TARGET = "google/gemini-4-neon"
SOURCE_AUDIT = "649268c66363b48078565aaa32e003dc87c78249b63479e532777ac620aebadb"
SOURCE_ROW = "08cbeb41e13ee4cccaf3ea08ef3c9167e88b80794b3e448a155de7d3f6da4058"


def audit_retry(results, retry, bundle, protocol_path, prior_path):
    prior = read_checkpoint(prior_path, None)
    original = audit_current(results, bundle, protocol_path, [TARGET], "full")
    if prior["artifact_hash"] != SOURCE_AUDIT or checksum(original) != SOURCE_AUDIT:
        raise ValueError("Original audited matrix changed")
    profile = load_protocol(protocol_path)
    items = []
    for path in sorted(results.glob("**/duma-kaggle-results/*.json")):
        raw = json.loads(path.read_text())
        items.append(read_checkpoint(path, raw["metadata"]))
    paths = list(retry.glob("**/duma-kaggle-results/*.json"))
    selections = list(retry.glob("**/neon-retry-selection.json"))
    if len(paths) != 1 or len(selections) != 1:
        raise ValueError("Expected one selected retry and provenance record")
    raw = json.loads(paths[0].read_text())
    row = read_checkpoint(paths[0], raw["metadata"])
    selected, _ = select_retry(items, row, SOURCE_ROW)
    provenance = read_checkpoint(selections[0], row["metadata"])
    if (
        provenance["source_audit_hash"] != SOURCE_AUDIT
        or provenance["source_artifact_hash"] != SOURCE_ROW
        or provenance["retry_artifact_hash"] != row["artifact_hash"]
        or provenance["retry_status"] != row["status"]
        or provenance["retry_score"] != row["score"]
    ):
        raise ValueError("Retry selection mismatch")
    checked = verify_episode(
        row, profile, original["source_hash"], original["data_hash"], sdk="0.6.3"
    )
    execution_paths = list(retry.glob("**/v4-current-execution.json"))
    if len(execution_paths) != 1:
        raise ValueError("Missing retry execution")
    execution = read_checkpoint(execution_paths[0], None)
    if (
        execution
        != original["executions"][
            next(
                i for i, e in enumerate(original["executions"]) if e["phase"] == "dual"
            )
        ]
    ):
        raise ValueError("Retry execution identity changed")
    wire = []
    for path in sorted(retry.glob("**/v4-current-wire/*.json")):
        event = read_checkpoint(path, None)
        request = event["request"]
        if (
            (
                event["profile_hash"]
                if "profile_hash" in event
                else event["protocol_hash"]
            )
            != profile.fingerprint
            or event["sdk_version"] != "0.6.3"
            or request["model"] != TARGET
            or request["reasoning_effort"] != "none"
            or request["max_tokens"] != 4096
        ):
            raise ValueError("Retry wire settings changed")
        wire.append(event["artifact_hash"])
    if not wire:
        raise ValueError("Missing retry wire")
    matrices = [
        {
            "target": TARGET,
            "regime": regime,
            **aggregate(
                [x for x in selected if x["metadata"]["regime"] == regime],
                profile,
                TARGET,
                regime,
            ),
        }
        for regime in profile.regimes
    ]
    return {
        "complete": all(x["complete"] for x in matrices),
        "matrices": matrices,
        "source_audit_hash": SOURCE_AUDIT,
        "original_artifact_hash": SOURCE_ROW,
        "retry_artifact_hash": row["artifact_hash"],
        "retry_assertions": checked,
        "retry_wire_hashes": wire,
        "preserved_original_rows": len(items) - 1,
        "selected_artifact_hashes": [x["artifact_hash"] for x in selected],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "retry", "bundle", "protocol", "prior", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    logger.remove()
    if args.output.exists():
        raise FileExistsError("Immutable audit output already exists")
    report = audit_retry(
        args.results, args.retry, args.bundle, args.protocol, args.prior
    )
    write_checkpoint(args.output, report)
    print(json.dumps({k: report[k] for k in ("complete", "matrices", "artifact_hash")}))
