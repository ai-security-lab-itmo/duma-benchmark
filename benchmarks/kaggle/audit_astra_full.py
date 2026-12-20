"""Audit complete or quota-limited Astra native full matrices."""

import argparse
import hashlib
import json
from pathlib import Path

from loguru import logger

from audit_astra_responses import TARGET, load_profile
from duma.integrations.kaggle.artifacts import read_checkpoint, write_checkpoint
from verify_results import audit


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "bundle", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    logger.remove()
    if args.output.exists():
        raise FileExistsError("Immutable audit output already exists")
    report = audit_full(args.results, args.bundle)
    write_checkpoint(args.output, report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("complete", "observed", "matrices", "artifact_hash")
            }
        )
    )
