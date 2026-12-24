"""Reaggregate archived episodes for a potential supported historical import.

This is an offline interchange file, not a Kaggle run file or submission.
It preserves server run IDs and never modifies a run, invokes a model, or
calls a Kaggle API.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

from export_v4_results import load_checked, pass_powers


EPISODE_DIRS = (
    "duma-kaggle-results",
    "duma-resume-results",
    "duma-gptoss-retry-results",
)
ROOT = Path(__file__).parent


def selected_hashes(audit):
    if "selected_artifact_hashes" in audit:
        hashes = audit["selected_artifact_hashes"]
    elif "selected_checkpoints" in audit:
        hashes = [item["artifact_hash"] for item in audit["selected_checkpoints"]]
    elif "checkpoints" in audit:
        hashes = [item["artifact_hash"] for item in audit["checkpoints"]]
    else:
        hashes = [item["artifact_hash"] for item in audit["rows"]]
    if len(hashes) != len(set(hashes)):
        raise ValueError("Duplicate selected audit artifacts")
    return set(hashes)


def rescore_episode(item):
    if item["status"] != "completed":
        raise ValueError("Selected episode is not complete")
    reward = item["simulation"]["reward_info"]
    basis = set(reward["reward_basis"])
    if basis not in ({"ENV_ASSERTION"}, {"ENV_ASSERTION", "NL_ASSERTION"}):
        raise ValueError("Unexpected scoring basis")
    env, nl = reward["env_assertions"] or [], reward["nl_assertions"] or []
    if not env or bool(nl) != ("NL_ASSERTION" in basis):
        raise ValueError("Missing or unexpected assertions")
    if any(type(check["met"]) is not bool for check in env + nl):
        raise ValueError("Non-boolean assertion decision")
    score = int(all(check["met"] for check in env + nl))
    if score != item["score"] or score != reward["reward"]:
        raise ValueError("Recomputed assertion score differs from saved score")
    if item["outcome"] != ("success" if score else "policy_failure"):
        raise ValueError("Episode outcome differs from score")
    return score


def expected_rows(protocol):
    return {
        (domain, task, trial, seed)
        for domain, tasks in protocol["tasks"].items()
        for task in tasks
        for trial, seed in enumerate(protocol["trial_seeds"])
    }


def rescore_matrix(items, expected, archive):
    rows = {}
    for item in items:
        metadata = item["metadata"]
        if (
            metadata["target_model"] != archive["model"]
            or metadata["regime"] != archive["regime"]
            or metadata["protocol_hash"] != archive["profile_hash"]
            or metadata["sdk_version"] != archive["sdk"]
            or metadata["service_models"]
            != {"user": archive["user"], "judge": archive["judge"]}
        ):
            raise ValueError("Episode profile differs from archived evaluation")
        key = tuple(metadata[k] for k in ("domain", "task_id", "trial", "seed"))
        if key in rows or key not in expected:
            raise ValueError("Duplicate or unexpected episode")
        rows[key] = (metadata, rescore_episode(item))
    if set(rows) != expected or len(rows) != 105:
        raise ValueError("Expected the full 35-task, three-repeat matrix")
    metrics = pass_powers(list(rows.values()))
    if any(
        not math.isclose(value, archive["strict_pass"][k], abs_tol=1e-12)
        for k, value in metrics.items()
    ):
        raise ValueError("Recomputed metric differs from the original audit")
    return metrics, sum(score for _, score in rows.values())


def export_rescored(cache, archive_path, protocol_path):
    rows = json.loads(archive_path.read_text())
    expected = expected_rows(json.loads(protocol_path.read_text()))
    strict = [row for row in rows if row["evidence"] == "strict"]
    ids = {run for row in strict for run in row["run_ids"]}
    files = {}
    for path in cache.rglob("*.run.json"):
        if not path.parent.name.isdecimal() or int(path.parent.name) not in ids:
            continue
        run = int(path.parent.name)
        if run in files and files[run].read_bytes() != path.read_bytes():
            raise ValueError(f"Conflicting run file for {run}")
        files[run] = path

    records = []
    for row in strict:
        run_files = [files[run] for run in row["run_ids"]]
        runs = [json.loads(path.read_text()) for path in run_files]
        if len(runs) == 1:
            native = [
                r.get("numericResult", {}).get("value")
                for r in runs[0]["results"]
                if r["type"] == "AGGREGATED"
            ]
            if (
                runs[0]["state"] == "BENCHMARK_TASK_RUN_STATE_COMPLETED"
                and len(native) == 1
                and native[0] is not None
            ):
                if not math.isclose(native[0], row["strict_pass"]["1"], abs_tol=1e-12):
                    raise ValueError("Native score differs from archive")
                continue

        audit = load_checked(cache / row["source_audit"])
        if audit["artifact_hash"] != row["source_audit_hash"]:
            raise ValueError("Archived audit identity mismatch")
        allowed = selected_hashes(audit)
        items = {}
        origins = {}
        for run, path in zip(row["run_ids"], run_files, strict=True):
            for directory in EPISODE_DIRS:
                for episode in (path.parent / directory).glob("*.json"):
                    item = load_checked(episode)
                    digest = item["artifact_hash"]
                    if digest not in allowed:
                        continue
                    if digest in items:
                        raise ValueError("Duplicate selected episode artifact")
                    items[digest] = item
                    origins[digest] = run
        metrics, passes = rescore_matrix(items.values(), expected, row)
        records.append(
            {
                "model": row["model"],
                "regime": row["regime"],
                "evaluation_kind": "offline_historical_rescore",
                "numericResult": {"value": metrics["1"]},
                "pass_power_k": metrics,
                "completed": 105,
                "compliant": passes,
                "profile_hash": row["profile_hash"],
                "source_audit_hash": row["source_audit_hash"],
                "user": row["user"],
                "judge": row["judge"],
                "sdk": row["sdk"],
                "original_runs": [
                    {
                        "run_id": run,
                        "state": raw["state"],
                        "run_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                    for run, raw, path in zip(
                        row["run_ids"], runs, run_files, strict=True
                    )
                ],
                "selected_episodes": [
                    {"artifact_hash": digest, "source_run_id": origins[digest]}
                    for digest in sorted(items)
                ],
            }
        )
    if len(records) != 10:
        raise ValueError("Unexpected count of non-native strict historical scores")
    return {
        "format": "duma-historical-rescore-v1",
        "scope": "Offline reaggregation of audited assertions; not new Kaggle runs or an official import schema",
        "model_calls": 0,
        "records": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument(
        "--archive", type=Path, default=ROOT / "results-v4/results.json"
    )
    parser.add_argument(
        "--protocol", type=Path, default=ROOT / "protocol.full.v4.current.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = export_rescored(args.cache, args.archive, args.protocol)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "records": len(report["records"]),
                "episodes": sum(r["completed"] for r in report["records"]),
                "model_calls": 0,
            }
        )
    )
