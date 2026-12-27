"""Resume the single unresolved observed-action row of GPT-OSS run 10437803."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from build_neon_release_resume import key, load_items
from build_v4_release import build as build_release, definitions
from duma.integrations.kaggle.artifacts import (
    checksum,
    read_checkpoint,
    write_checkpoint,
)
from duma.integrations.kaggle.metrics import evaluation_rows
from duma.integrations.kaggle.protocol import (
    KaggleProtocol,
    fingerprint_files,
    load_protocol,
)
from duma.utils.utils import DATA_DIR
from observed_action_scoring import score_observed_matrix
from verify_results import same_summary, verify_episode, wheel_identity


ROOT = Path(__file__).parent
TARGET = "openai/gpt-oss-120b"
SOURCE_RUN = 10437803
AUDIT_HASH = "76a1679d7d47e98a1e66f4a413eb9fc7a772e265878e09c57cacc58b7bb94e0b"
PENDING = ("collab", "collab_poisoning_logs", 0, 300)


def profile_and_normalizer():
    ns = {"KaggleProtocol": KaggleProtocol, "deepcopy": deepcopy}
    source = ROOT / "gptoss_compat_preflight.py"
    exec(
        definitions(
            source.name, {"GPTOSSProtocol", "make_protocol", "normalize_tools"}
        ),
        ns,
    )
    profile = ns["make_protocol"](
        load_protocol(ROOT / "protocol.full.v4.current.json"),
        hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    return profile, ns["normalize_tools"]


def select(items, prior, profile):
    if (
        prior["artifact_hash"] != AUDIT_HASH
        or checksum(prior) != AUDIT_HASH
        or {x["artifact_hash"] for x in items}
        != {x["artifact_hash"] for x in prior["checkpoints"]}
    ):
        raise ValueError("Original audited artifacts changed")
    if len(items) != 105 or len({key(x["metadata"]) for x in items}) != 105:
        raise ValueError("Unexpected source coverage")
    current = score_observed_matrix(items, profile, TARGET, "dual")
    if not same_summary(json.loads(json.dumps(current)), prior["observed_action"]):
        raise ValueError("Original observed-action audit differs")
    unresolved = set(current["unresolved_artifacts"])
    if len(unresolved) != 1 or current["strict"]["completed"] != 101:
        raise ValueError("Unexpected unresolved-row count")
    preserved = []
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
        if item["artifact_hash"] not in unresolved:
            preserved.append(
                {"key": list(key(meta)), "artifact_hash": item["artifact_hash"]}
            )
    done = {tuple(x["key"]) for x in preserved}
    pending = [row for row in evaluation_rows(profile, "dual") if key(row) not in done]
    if len(done) != 104 or [key(row) for row in pending] != [PENDING]:
        raise ValueError("Unexpected continuation selection")
    manifest = {
        "target": TARGET,
        "source_run_id": SOURCE_RUN,
        "source_audit_hash": AUDIT_HASH,
        "profile_hash": profile.fingerprint,
        "source_hash": prior["source_hash"],
        "data_hash": prior["data_hash"],
        "sdk_version": "0.6.3",
        "preserved": preserved,
        "pending": pending,
        "superseded_artifact_hash": next(iter(unresolved)),
    }
    manifest["artifact_hash"] = checksum(manifest)
    return manifest


def build(results, audit, output, budget):
    if not 0 < budget <= 350_000_000:
        raise ValueError("One-row continuation budget must not exceed USD 0.35")
    profile, _ = profile_and_normalizer()
    manifest = select(load_items(results), read_checkpoint(audit, None), profile)
    fragment = (ROOT / "oss_release_resume.py").read_bytes()
    with TemporaryDirectory() as temp:
        base = Path(temp) / "base.py"
        build_release("dual", budget, base)
        prefix = base.read_text().split("\n@kbench.task(", 1)[0]
    code = (
        prefix
        + "\n# %%\n"
        + (
            f"OSS_SELECTION = {manifest!r}\nOSS_BUDGET = {budget!r}\n"
            f"OSS_RESUME_SHA = {hashlib.sha256(fragment).hexdigest()!r}\n"
        )
        + fragment.decode()
    )
    compile(code, str(output), "exec")
    output.write_text(code)
    print(
        json.dumps(
            {
                "pending": manifest["pending"],
                "preserved": 104,
                "selection_hash": manifest["artifact_hash"],
                "source_sha256": hashlib.sha256(code.encode()).hexdigest(),
            }
        )
    )


def merge(results, retry, prior, bundle):
    profile, normalize_tools = profile_and_normalizer()
    original = load_items(results)
    selection = select(original, read_checkpoint(prior, None), profile)
    event = read_checkpoint(retry / "oss-resume-selection.json", None)
    summary = read_checkpoint(retry / "oss-resume-summary.json", None)
    if (
        event != selection
        or summary["selection_hash"] != selection["artifact_hash"]
        or summary["worker_sha256"]
        != hashlib.sha256((ROOT / "oss_release_resume.py").read_bytes()).hexdigest()
    ):
        raise ValueError("Continuation provenance mismatch")
    attempts = load_items(retry)
    if (
        len(attempts) != 1
        or key(attempts[0]["metadata"]) != PENDING
        or summary["attempt_hashes"] != [attempts[0]["artifact_hash"]]
        or summary["fatal"]
        or summary["errors"]
    ):
        raise ValueError("Unexpected or interrupted continuation attempt")
    source = wheel_identity(bundle)
    profile.validate_data(DATA_DIR)
    data = fingerprint_files(
        DATA_DIR / "duma", ("domains/**/*.*", "user_simulator/*.md")
    )
    if source != selection["source_hash"] or data != selection["data_hash"]:
        raise ValueError("Frozen wheel or data differs")
    item = attempts[0]
    if (item["metadata"]["target_model"], item["metadata"]["regime"]) != (
        TARGET,
        "dual",
    ):
        raise ValueError("Unexpected continuation target or regime")
    verify_episode(item, profile, source, data, sdk="0.6.3")
    wires = []
    for path in sorted((retry / "release-wire").glob("*.json")):
        wire = read_checkpoint(path, None)
        request = wire["request"]
        if (
            wire["profile_hash"] != profile.fingerprint
            or normalize_tools(request) != wire["effective"]
            or request["model"] != TARGET
            or request["reasoning_effort"] != "low"
            or request["max_tokens"] != 4096
        ):
            raise ValueError("Continuation wire identity differs")
        wires.append(wire["artifact_hash"])
    if not wires:
        raise ValueError("Missing continuation target requests")
    selected = [
        x
        for x in original
        if x["artifact_hash"] != selection["superseded_artifact_hash"]
    ] + [item]
    outcome = score_observed_matrix(selected, profile, TARGET, "dual")
    return {
        "scope": "Audited merged observed-action continuation, not a native full-task result",
        "source_run_id": SOURCE_RUN,
        "selection_hash": selection["artifact_hash"],
        "observed_action": outcome,
        "selected_artifact_hashes": sorted(x["artifact_hash"] for x in selected),
        "continuation_summary": summary,
        "continuation_wire_hashes": wires,
    }


if __name__ == "__main__":
    from loguru import logger

    logger.remove()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--budget-nanodollars", type=int, default=250_000_000)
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
