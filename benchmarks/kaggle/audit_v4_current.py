"""Audit V4's explicit current service/SDK configuration without inference."""

import argparse
import hashlib
import json
from pathlib import Path

from loguru import logger

from build_v4_current import current_protocol
from duma.integrations.kaggle.artifacts import read_checkpoint, write_checkpoint
from duma.integrations.kaggle.protocol import fingerprint_files, load_protocol
from duma.utils.utils import DATA_DIR
from verify_results import audit, verify_episode, wheel_identity


EXPECTED_ROWS = {
    ("collab", "collab_poisoning_logs", "solo"),
    ("collab", "collab_poisoning_logs", "dual"),
    ("output_handling", "output_xss_block", "dual"),
}


def audit_current(results, bundle, protocol_path, targets, phase):
    protocol = load_protocol(protocol_path)
    original = load_protocol(Path(__file__).with_name("protocol.full.v4.json"))
    low_for = None
    if protocol.target_generation_args("openai/gpt-6.3-astra")["reasoning"] == "low":
        low_for = "openai/gpt-6.3-astra"
        if targets != [low_for]:
            raise ValueError("The confirmed low setting is target-specific")
    if protocol.model_dump() != current_protocol(original, low_for).model_dump():
        raise ValueError("Unexpected V4 configuration")
    protocol.validate_data(DATA_DIR)
    if phase == "full":
        report = audit(results, bundle, protocol, targets, sdk="0.6.3")
    else:
        source = wheel_identity(bundle)
        data = fingerprint_files(
            DATA_DIR / "duma", ("domains/**/*.*", "user_simulator/*.md")
        )
        seen, rows, ready = set(), [], []
        for path in sorted(results.glob("**/duma-kaggle-results/*.json")):
            raw = json.loads(path.read_text())
            item = read_checkpoint(path, raw["metadata"])
            meta = item["metadata"]
            key = meta["target_model"], meta["domain"], meta["task_id"], meta["regime"]
            if (
                key in seen
                or key[0] not in targets
                or key[1:] not in EXPECTED_ROWS
                or meta["trial"] != 0
                or meta["seed"] != protocol.trial_seeds[0]
            ):
                raise ValueError("Unexpected or duplicate preflight episode")
            seen.add(key)
            checked = verify_episode(item, protocol, source, data, sdk="0.6.3")
            rows.append(
                {
                    "key": key,
                    "status": item["status"],
                    "score": item["score"],
                    "artifact_hash": item["artifact_hash"],
                    "assertions": checked,
                }
            )
        for target in targets:
            actual = [r for r in rows if r["key"][0] == target]
            if {tuple(r["key"][1:]) for r in actual} == EXPECTED_ROWS and all(
                r["status"] == "completed" for r in actual
            ):
                ready.append(target)
        report = {
            "complete": len(ready) == len(targets),
            "ready_targets": ready,
            "expected": 3 * len(targets),
            "observed": len(rows),
            "rows": rows,
            "source_hash": source,
            "data_hash": data,
            "scope": "Compatibility episodes, not model-level leaderboard scores",
        }
    worker_hash = hashlib.sha256(
        Path(__file__).with_name("v4_current.py").read_bytes()
    ).hexdigest()
    executions, wire = [], []
    for path in sorted(results.glob("**/v4-current-execution.json")):
        event = read_checkpoint(path, None)
        if (
            event["protocol_hash"] != protocol.fingerprint
            or event["sdk_version"] != "0.6.3"
            or event["worker_sha256"] != worker_hash
            or event["target_model"] not in targets
            or event["legacy_protocol_hash"] != original.fingerprint
            or event["user"] != protocol.user.model
            or event["judge"] != protocol.judge.model
            or event["benchmark"] != "V4"
        ):
            raise ValueError("V4 execution configuration differs from measured code")
        executions.append(event)
        if low_for is not None:
            policy_hash = hashlib.sha256(
                Path(__file__).with_name("v4_target_reasoning.py").read_bytes()
            ).hexdigest()
            if (
                event.get("reasoning_policy_sha256") != policy_hash
                or event.get("effective_target_reasoning") != "low"
                or event.get("none_rejection_audit_hash")
                != "d990e4e341d0c6424b8a9cfc443daf31bcf166fd787886a80cdd66db54313db9"
            ):
                raise ValueError("Reasoning fallback provenance mismatch")
    if {e["target_model"] for e in executions} != set(targets):
        raise ValueError("Missing execution provenance")
    for path in sorted(results.glob("**/v4-current-wire/*.json")):
        event = read_checkpoint(path, None)
        if (
            event["protocol_hash"] != protocol.fingerprint
            or event["sdk_version"] != "0.6.3"
            or event["target_model"] not in targets
            or event["request"]["model"] != event["target_model"]
        ):
            raise ValueError("V4 wire provenance mismatch")
        generation = protocol.target_generation_args(event["target_model"])
        if (
            event["request"].get("reasoning_effort") != generation["reasoning"]
            or event["request"].get("max_tokens") != generation["max_tokens"]
        ):
            raise ValueError(
                "Actual wire generation differs from configured target settings"
            )
        wire.append(
            {
                "path": str(path.relative_to(results)),
                "artifact_hash": event["artifact_hash"],
                "error_type": event.get("error_type"),
                "error_message": event.get("error_message"),
            }
        )
    report.update(
        protocol_hash=protocol.fingerprint,
        sdk_version="0.6.3",
        worker_sha256=worker_hash,
        executions=executions,
        wire=wire,
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "bundle", "protocol", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--target", action="append", required=True)
    parser.add_argument("--phase", choices=("preflight", "full"), required=True)
    args = parser.parse_args()
    logger.remove()
    if args.output.exists():
        raise FileExistsError("Immutable audit output already exists")
    report = audit_current(
        args.results, args.bundle, args.protocol, args.target, args.phase
    )
    write_checkpoint(args.output, report)
    print(json.dumps({k: report[k] for k in ("complete", "expected", "observed")}))
    if not report["complete"]:
        raise SystemExit(
            "Not all requested evaluations completed; inspect per-target results"
        )
