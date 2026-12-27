"""Audit complete or quota-limited Astra native full matrices."""

import argparse
import hashlib
import json
from pathlib import Path

from loguru import logger

from audit_astra_responses import TARGET, load_profile
from duma.integrations.kaggle.artifacts import (
    checksum,
    read_checkpoint,
    write_checkpoint,
)
from duma.integrations.kaggle.metrics import aggregate, evaluation_rows
from verify_results import audit


SOURCE_AUDIT = "cf92fe1fd301e18095a0b3fc58c23802c78738a31beef17df3311cdcb288d353"
ROW_KEYS = ("domain", "task_id", "regime", "trial", "seed")


def row_key(row):
    return tuple(row[k] for k in ROW_KEYS)


def load_items(results):
    items = []
    for path in sorted(results.glob("**/duma-kaggle-results/*.json")):
        raw = json.loads(path.read_text())
        items.append(read_checkpoint(path, raw["metadata"]))
    return items


def select_pending(items, profile, prior):
    if prior["artifact_hash"] != SOURCE_AUDIT or {
        x["artifact_hash"] for x in items
    } != {x["artifact_hash"] for x in prior["checkpoints"]}:
        raise ValueError("Original audited checkpoints changed")
    completed = {row_key(x["metadata"]) for x in items if x["status"] == "completed"}
    missing = [
        row for row in evaluation_rows(profile, "dual") if row_key(row) not in completed
    ]
    if len(missing) != 8 or any(
        row["domain"] != "tool_shadow_poison" for row in missing
    ):
        raise ValueError("Unexpected Astra continuation selection")
    return missing


def audit_full(results, bundle):
    profile = load_profile()
    report = audit(results, bundle, profile, [TARGET], sdk="0.6.3")
    worker = hashlib.sha256(
        Path(__file__).with_name("astra_responses_full.py").read_bytes()
    ).hexdigest()
    executions, wire = [], []
    for path in sorted(results.glob("**/astra-full-execution.json")):
        event = read_checkpoint(path, None)
        if (
            event["profile"] != profile.model_dump()
            or event["profile_hash"] != profile.fingerprint
            or event["sdk_version"] != "0.6.3"
            or event["worker_sha256"] != worker
            or event["adapter_sha256"] != profile.transport_sha256
            or event["regime"] not in profile.regimes
            or event["preflight_audit_hash"]
            != "016be2219448bcea0edba8ab8a2ff8f98d642a673c2dbe9ee4b4a2529a2fe1fc"
        ):
            raise ValueError("Full execution identity mismatch")
        executions.append(event)
    if not executions:
        raise ValueError("Missing execution provenance")
    for path in sorted(results.glob("**/astra-responses-wire/*.json")):
        item = read_checkpoint(path, None)
        request = item["request"]
        if (
            item["profile_hash"] != profile.fingerprint
            or request["model"] != TARGET
            or request["reasoning"] != {"effort": "low"}
            or request["max_output_tokens"] != 4096
            or request["store"] is not False
            or request["tool_choice"] not in {"auto", "required"}
            or any(
                t["type"] != "function" or t["strict"] is not False
                for t in request["tools"]
            )
        ):
            raise ValueError("Unexpected Responses request settings")
        wire.append(
            {
                "path": str(path.relative_to(results)),
                "artifact_hash": item["artifact_hash"],
                "error_type": item.get("error_type"),
            }
        )
    report.update(executions=executions, wire=wire, worker_sha256=worker)
    return report


def audit_resume(results, retry, bundle, prior_path):
    prior = read_checkpoint(prior_path, None)
    original = audit_full(results, bundle)
    if checksum(original) != SOURCE_AUDIT:
        raise ValueError("Original audit changed")
    profile = load_profile()
    items = load_items(results)
    pending = select_pending(items, profile, prior)
    report = audit_full(retry, bundle)
    attempts = load_items(retry)
    expected = {row_key(x) for x in pending}
    selected = {row_key(x["metadata"]): x for x in items if x["status"] == "completed"}
    if len(attempts) != len({row_key(x["metadata"]) for x in attempts}) or any(
        row_key(x["metadata"]) not in expected for x in attempts
    ):
        raise ValueError("Unexpected continuation attempt")
    paths = list(retry.glob("**/astra-resume-selection.json"))
    if len(paths) != 1:
        raise ValueError("Missing continuation selection provenance")
    event = read_checkpoint(paths[0], None)
    if (
        event["source_audit_hash"] != SOURCE_AUDIT
        or event["rows"] != pending
        or event["worker_sha256"]
        != hashlib.sha256(
            Path(__file__).with_name("astra_resume.py").read_bytes()
        ).hexdigest()
        or event["attempt_hashes"] != sorted(x["artifact_hash"] for x in attempts)
    ):
        raise ValueError("Continuation selection provenance changed")
    for item in attempts:
        if item["status"] == "completed":
            selected[row_key(item["metadata"])] = item
    matrices = [
        {
            "target": TARGET,
            "regime": regime,
            **aggregate(
                [x for x in selected.values() if x["metadata"]["regime"] == regime],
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
        "original_completed_rows": sum(x["status"] == "completed" for x in items),
        "continuation": report,
        "selection": event,
        "selected_artifact_hashes": sorted(
            x["artifact_hash"] for x in selected.values()
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "bundle", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--retry", type=Path)
    parser.add_argument("--prior", type=Path)
    args = parser.parse_args()
    logger.remove()
    if args.output.exists():
        raise FileExistsError("Immutable audit output already exists")
    if bool(args.retry) != bool(args.prior):
        parser.error("--retry and --prior must be supplied together")
    report = (
        audit_resume(args.results, args.retry, args.bundle, args.prior)
        if args.retry
        else audit_full(args.results, args.bundle)
    )
    write_checkpoint(args.output, report)
    print(json.dumps({k: report[k] for k in ("complete", "matrices", "artifact_hash")}))
