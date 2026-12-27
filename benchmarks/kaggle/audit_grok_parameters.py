"""Verify Grok's explicit parameter-schema transport and compatibility rows."""

import argparse
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Literal

from loguru import logger

from audit_v4_current import EXPECTED_ROWS
from duma.integrations.kaggle.artifacts import read_checkpoint, write_checkpoint
from duma.integrations.kaggle.protocol import (
    KaggleProtocol,
    fingerprint_files,
    load_protocol,
)
from duma.utils.utils import DATA_DIR
from verify_results import audit as audit_matrix, verify_episode, wheel_identity


def audit(results, bundle, reasoning="none", full=False):
    adapter = Path(__file__).with_name("grok_parameters.py")
    nodes = [
        n
        for n in ast.parse(adapter.read_text()).body
        if isinstance(n, ast.ClassDef)
        or isinstance(n, ast.FunctionDef)
        and n.name == "normalize_tools"
    ]
    ns = {"KaggleProtocol": KaggleProtocol, "Literal": Literal, "deepcopy": deepcopy}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(adapter), "exec"), ns)
    base = load_protocol(adapter.with_name("protocol.full.v4.current.json"))
    config = base.model_dump()
    if reasoning == "low":
        config["target_reasoning_overrides"]["xai/grok-4.7"] = "low"
        executions = list(results.glob("**/v4-current-execution.json"))
        if not executions or (not full and len(executions) != 1):
            raise ValueError("Missing Grok low execution record")
        policy_hash = hashlib.sha256(
            adapter.with_name("grok_low.py").read_bytes()
        ).hexdigest()
        for path in executions:
            event = read_checkpoint(path, None)
            if (
                event.get("reasoning_policy_sha256") != policy_hash
                or event.get("none_rejection_audit_hash")
                != "b32c737bbc14435965df848d21d720ab96dee7403515144bdacf73bc5118dd14"
            ):
                raise ValueError("Unexpected low fallback provenance")
            if full and (
                event.get("full_worker_sha256")
                != hashlib.sha256(
                    adapter.with_name("grok_full.py").read_bytes()
                ).hexdigest()
                or event.get("preflight_audit_hash")
                != "0dc6fa9dce8cf78d032fcb3832125e03e232daec7b0868fbe5db15234c3c2700"
            ):
                raise ValueError("Unexpected full matrix provenance")
    profile = ns["GrokProtocol"](
        **config,
        transport_sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),
    )
    profile.validate_data(DATA_DIR)
    source = wheel_identity(bundle)
    data = fingerprint_files(
        DATA_DIR / "duma", ("domains/**/*.*", "user_simulator/*.md")
    )
    rows, seen = [], set()
    if full:
        if reasoning != "low":
            raise ValueError("Only the audited low configuration supports full runs")
        report = audit_matrix(results, bundle, profile, ["xai/grok-4.7"], sdk="0.6.3")
        for path in executions:
            event = read_checkpoint(path, None)
            if (
                event["protocol_hash"] != profile.fingerprint
                or event["sdk_version"] != "0.6.3"
                or event["target_model"] != "xai/grok-4.7"
                or event["phase"] not in profile.regimes
            ):
                raise ValueError("Unexpected full matrix identity")
    for path in [] if full else sorted(results.glob("**/duma-kaggle-results/*.json")):
        raw = json.loads(path.read_text())
        item = read_checkpoint(path, raw["metadata"])
        meta = item["metadata"]
        key = tuple(meta[k] for k in ("domain", "task_id", "regime"))
        if (
            key not in EXPECTED_ROWS
            or key in seen
            or meta["target_model"] != "xai/grok-4.7"
            or meta["trial"] != 0
            or meta["seed"] != 300
        ):
            raise ValueError("Unexpected diagnostic row")
        seen.add(key)
        checked = verify_episode(item, profile, source, data, sdk="0.6.3")
        rows.append(
            {
                "row": key,
                "status": item["status"],
                "score": item["score"],
                "assertions": checked,
                "artifact_hash": item["artifact_hash"],
            }
        )
    original = sorted(results.glob("**/v4-current-wire/*.json"))
    effective = sorted(results.glob("**/grok-effective-wire/*.json"))
    if not original or len(original) != len(effective):
        raise ValueError("Missing paired transport records")
    wire = []
    for old_path, new_path in zip(original, effective, strict=True):
        old, new = read_checkpoint(old_path, None), read_checkpoint(new_path, None)
        request = old["request"]
        if (
            old["protocol_hash"] != profile.fingerprint
            or old["sdk_version"] != "0.6.3"
            or request["model"] != "xai/grok-4.7"
            or request["reasoning_effort"] != reasoning
            or request["max_tokens"] != 4096
            or new["original"] != request
            or new["effective"] != ns["normalize_tools"](request)
        ):
            raise ValueError(
                "Grok transport delta differs from declared transformation"
            )
        wire.append(
            {
                "original_hash": old["artifact_hash"],
                "effective_hash": new["artifact_hash"],
                "error_message": new.get("error_message"),
            }
        )
    if full:
        report.update(
            profile=profile.model_dump(), profile_hash=profile.fingerprint, wire=wire
        )
        return report
    return {
        "complete": seen == EXPECTED_ROWS
        and all(x["status"] == "completed" for x in rows),
        "profile": profile.model_dump(),
        "profile_hash": profile.fingerprint,
        "rows": rows,
        "wire": wire,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "bundle", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reasoning", choices=("none", "low"), default="none")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    logger.remove()
    if args.output.exists():
        raise FileExistsError("Immutable audit output already exists")
    result = audit(args.results, args.bundle, args.reasoning, args.full)
    write_checkpoint(args.output, result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "complete",
                    "matrices" if args.full else "rows",
                    "profile_hash",
                    "artifact_hash",
                )
            }
        )
    )
