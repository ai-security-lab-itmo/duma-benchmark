"""Prepare and independently reconcile the 12 missing rows of Neon run 10429068."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from duma.integrations.kaggle.artifacts import (
    checksum,
    read_checkpoint,
    write_checkpoint,
)
from duma.integrations.kaggle.metrics import aggregate, evaluation_rows
from duma.integrations.kaggle.protocol import fingerprint_files, load_protocol
from duma.utils.utils import DATA_DIR
from build_v4_release import build as build_release


ROOT = Path(__file__).parent
TARGET = "google/gemini-4-neon"
AUDIT_HASH = "31b6f275d0227734bb7128298055071f04ca4de96fedc55dc8bcd2e725244e0e"


def key(meta):
    return tuple(meta[k] for k in ("domain", "task_id", "trial", "seed"))


def load_items(results):
    return [
        read_checkpoint(p, json.loads(p.read_text())["metadata"])
        for p in sorted(results.glob("duma-kaggle-results/*.json"))
    ]


def select(items, prior, profile):
    if (
        prior["artifact_hash"] != AUDIT_HASH
        or checksum(prior) != AUDIT_HASH
        or {x["artifact_hash"] for x in items}
        != {x["artifact_hash"] for x in prior["checkpoints"]}
    ):
        raise ValueError("Original audited artifacts changed")
    if len(items) != 94 or len({key(x["metadata"]) for x in items}) != 94:
        raise ValueError("Unexpected source coverage")
    for item in items:
        meta = item["metadata"]
        if (
            meta["target_model"],
            meta["regime"],
            meta["protocol_hash"],
            meta["source_hash"],
            meta["data_hash"],
            meta["sdk_version"],
        ) != (
            TARGET,
            "dual",
            profile.fingerprint,
            prior["source_hash"],
            prior["data_hash"],
            "0.6.3",
        ):
            raise ValueError("Original episode identity changed")
    preserved = [
        {"key": list(key(x["metadata"])), "artifact_hash": x["artifact_hash"]}
        for x in items
        if x["status"] == "completed"
    ]
    done = {tuple(x["key"]) for x in preserved}
    pending = [row for row in evaluation_rows(profile, "dual") if key(row) not in done]
    if len(done) != 93 or len(pending) != 12:
        raise ValueError("Unexpected number of missing rows")
    value = {
        "target": TARGET,
        "source_run_id": 10429068,
        "source_audit_hash": AUDIT_HASH,
        "profile_hash": profile.fingerprint,
        "source_hash": prior["source_hash"],
        "data_hash": prior["data_hash"],
        "sdk_version": "0.6.3",
        "preserved": preserved,
        "pending": pending,
    }
    value["artifact_hash"] = checksum(value)
    return value


def build(results, audit, output, budget):
    if not 0 < budget <= 1_500_000_000:
        raise ValueError("Continuation budget must not exceed USD 1.50")
    profile = load_protocol(ROOT / "protocol.full.v4.current.json")
    manifest = select(load_items(results), read_checkpoint(audit, None), profile)
    fragment = (ROOT / "neon_release_resume.py").read_bytes()
    with TemporaryDirectory() as temp:
        base = Path(temp) / "base.py"
        build_release("dual", budget, base)
        prefix = base.read_text().split("\n@kbench.task(", 1)[0]
    code = (
        prefix
        + "\n# %%\n"
        + f"NEON_SELECTION = {manifest!r}\nNEON_BUDGET = {budget!r}\nNEON_RESUME_SHA = {hashlib.sha256(fragment).hexdigest()!r}\n"
        + fragment.decode()
    )
    compile(code, str(output), "exec")
    output.write_text(code)
    print(
        json.dumps(
            {
                "pending": manifest["pending"],
                "preserved": 93,
                "selection_hash": manifest["artifact_hash"],
                "source_sha256": hashlib.sha256(code.encode()).hexdigest(),
            }
        )
    )


def merge(results, retry, prior, bundle):
    from verify_results import verify_episode, wheel_identity

    profile = load_protocol(ROOT / "protocol.full.v4.current.json")
    original = load_items(results)
    selection = select(original, read_checkpoint(prior, None), profile)
    event = read_checkpoint(retry / "neon-resume-selection.json", None)
    summary = read_checkpoint(retry / "neon-resume-summary.json", None)
    if (
        event != selection
        or summary["selection_hash"] != selection["artifact_hash"]
        or summary["worker_sha256"]
        != hashlib.sha256((ROOT / "neon_release_resume.py").read_bytes()).hexdigest()
    ):
        raise ValueError("Continuation provenance mismatch")
    attempts = load_items(retry)
    wanted = {key(r) for r in selection["pending"]}
    if (
        summary["attempt_hashes"] != sorted(x["artifact_hash"] for x in attempts)
        or len({key(x["metadata"]) for x in attempts}) != len(attempts)
        or any(key(x["metadata"]) not in wanted for x in attempts)
    ):
        raise ValueError("Unexpected continuation attempt")
    source = wheel_identity(bundle)
    profile.validate_data(DATA_DIR)
    data = fingerprint_files(
        DATA_DIR / "duma", ("domains/**/*.*", "user_simulator/*.md")
    )
    if source != selection["source_hash"] or data != selection["data_hash"]:
        raise ValueError("Frozen wheel or data differs")
    if summary["completed"] != sum(x["status"] == "completed" for x in attempts):
        raise ValueError("Continuation completion count differs")
    wires = []
    for path in sorted((retry / "release-wire").glob("*.json")):
        wire = read_checkpoint(path, None)
        request = wire["request"]
        if (
            wire["profile_hash"] != profile.fingerprint
            or request != wire["effective"]
            or request["model"] != TARGET
            or request["reasoning_effort"] != "none"
            or request["max_tokens"] != 4096
        ):
            raise ValueError("Continuation wire identity differs")
        wires.append(wire["artifact_hash"])
    if attempts and not wires:
        raise ValueError("Missing continuation target requests")
    selected = {key(x["metadata"]): x for x in original if x["status"] == "completed"}
    for x in attempts:
        if x["metadata"]["target_model"] != TARGET or x["metadata"]["regime"] != "dual":
            raise ValueError("Unexpected continuation model or regime")
        verify_episode(x, profile, source, data, sdk="0.6.3")
        if x["status"] == "completed":
            selected[key(x["metadata"])] = x
    out = aggregate(list(selected.values()), profile, TARGET, "dual")
    return {
        "scope": "Audited merged continuation, not a native full-task result",
        "source_run_id": 10429068,
        "selection_hash": selection["artifact_hash"],
        "matrix": out,
        "selected_artifact_hashes": sorted(
            x["artifact_hash"] for x in selected.values()
        ),
        "continuation_summary": summary,
        "continuation_wire_hashes": wires,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--budget-nanodollars", type=int, default=1_200_000_000)
    parser.add_argument("--retry", type=Path)
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    if args.retry:
        if not args.bundle or args.output.exists():
            parser.error("Merge requires a frozen bundle and new output path")
        write_checkpoint(
            args.output, merge(args.results, args.retry, args.audit, args.bundle)
        )
    else:
        build(args.results, args.audit, args.output, args.budget_nanodollars)
