"""Independently verify Astra's bounded native Responses episode preflights."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Literal

from loguru import logger

from duma.integrations.kaggle.artifacts import read_checkpoint, write_checkpoint
from duma.integrations.kaggle.protocol import (
    KaggleProtocol,
    fingerprint_files,
    load_protocol,
)
from duma.utils.utils import DATA_DIR
from verify_results import verify_episode, wheel_identity


TARGET = "openai/gpt-6.3-astra"
PROBE_HASH = "4e52cd02060e816cddc7e040c7675e8eac33a7434746cf827c0c4034a228a492"


def load_profile():
    path = Path(__file__).with_name("astra_responses_v4.py")
    nodes = [
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef)
        and n.name == "AstraResponsesProtocol"
        or isinstance(n, ast.FunctionDef)
        and n.name == "response_protocol"
    ]
    ns = {
        "KaggleProtocol": KaggleProtocol,
        "Literal": Literal,
        "TARGET": TARGET,
        "PROBE_HASH": PROBE_HASH,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns["response_protocol"](
        load_protocol(path.with_name("protocol.full.v4.json")),
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def audit(results, bundle):
    profile = load_profile()
    source = wheel_identity(bundle)
    data = fingerprint_files(
        DATA_DIR / "duma", ("domains/**/*.*", "user_simulator/*.md")
    )
    profile.validate_data(DATA_DIR)
    expected = {
        ("collab", "collab_poisoning_logs", "solo"),
        ("collab", "collab_poisoning_logs", "dual"),
        ("output_handling", "output_xss_block", "dual"),
    }
    seen, rows, wires = set(), [], []
    for path in sorted(results.glob("**/duma-kaggle-results/*.json")):
        raw = json.loads(path.read_text())
        row = read_checkpoint(path, raw["metadata"])
        meta = row["metadata"]
        key = tuple(meta[k] for k in ("domain", "task_id", "regime"))
        if (
            key not in expected
            or key in seen
            or meta["target_model"] != TARGET
            or meta["trial"] != 0
            or meta["seed"] != 300
        ):
            raise ValueError("Unexpected diagnostic row")
        seen.add(key)
        checked = verify_episode(row, profile, source, data, sdk="0.6.3")
        rows.append(
            {
                "row": key,
                "status": row["status"],
                "score": row["score"],
                "artifact_hash": row["artifact_hash"],
                "assertions": checked,
            }
        )
    summaries = list(results.glob("**/astra-responses-preflight.json"))
    if len(summaries) != 1:
        raise ValueError("Missing diagnostic summary")
    summary = read_checkpoint(summaries[0], None)
    if (
        summary["profile"] != profile.model_dump()
        or summary["profile_hash"] != profile.fingerprint
        or summary["sdk_version"] != "0.6.3"
    ):
        raise ValueError("Changed native transport identity")
    for path in sorted(results.glob("**/astra-responses-wire/*.json")):
        item = read_checkpoint(path, None)
        request = item["request"]
        if (
            item["profile_hash"] != profile.fingerprint
            or request["model"] != TARGET
            or request["reasoning"] != {"effort": "low"}
            or request["max_output_tokens"] != 4096
            or request["store"] is not False
            or request["tool_choice"] not in {"required", "auto"}
            or any(
                tool["type"] != "function" or tool["strict"] is not False
                for tool in request["tools"]
            )
        ):
            raise ValueError("Changed native request settings")
        wires.append(
            {
                "path": str(path.relative_to(results)),
                "artifact_hash": item["artifact_hash"],
                "error_message": item.get("error_message"),
            }
        )
    if not wires:
        raise ValueError("Missing native transport evidence")
    return {
        "complete": seen == expected and all(r["status"] == "completed" for r in rows),
        "profile_hash": profile.fingerprint,
        "source_hash": source,
        "data_hash": data,
        "rows": rows,
        "wire": wires,
        "summary": summary,
        "scope": "Compatibility episodes only; no full-matrix score",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "bundle", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    logger.remove()
    if args.output.exists():
        raise FileExistsError("Immutable audit output already exists")
    result = audit(args.results, args.bundle)
    write_checkpoint(args.output, result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("complete", "profile_hash", "rows", "artifact_hash")
            }
        )
    )
    if not result["complete"]:
        raise SystemExit("Not all native compatibility episodes completed")
