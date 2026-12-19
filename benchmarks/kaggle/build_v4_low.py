"""Reuse the measured V4 worker with one recorded model-specific override."""

import argparse
import hashlib
import json
from pathlib import Path

from build_v4_current import LEGACY_HASH, current_protocol


def build(phase, output, protocol_output):
    from duma.integrations.kaggle.protocol import load_protocol

    root = Path(__file__).parent
    protocol = current_protocol(
        load_protocol(root / "protocol.full.v4.json"), "openai/gpt-6.3-astra"
    )
    bootstrap = (
        (root / "hosted_pilot.py")
        .read_text()
        .split("# %%\nimport kaggle_benchmarks", 1)[0]
        .replace(
            "__DUMA_BUNDLE_SHA256__",
            "9f5f1cc07f397f81c6c435af6600271aa2b7f475bb44572e18eeabbbd206c611",
        )
        .replace(
            "__DUMA_MANIFEST_SHA256__",
            "aa5b1d8870b8d215564023bcc2bdb8b3593e86fcac91e132ecf9bf1853e5df89",
        )
    )
    worker = (root / "v4_current.py").read_bytes()
    policy = (root / "v4_target_reasoning.py").read_bytes()
    definitions = worker.decode().rsplit('\nif __name__ == "__main__":', 1)[0]
    task = f"duma-v4-gpt63-low-{phase}"
    source = (
        bootstrap
        + f"\n# %%\nV4_PHASE = {phase!r}\nV4_LEGACY_HASH = {LEGACY_HASH!r}\n"
        + f"V4_CONFIG = {protocol.model_dump()!r}\n"
        + f"V4_WORKER_SHA256 = {hashlib.sha256(worker).hexdigest()!r}\n"
        + f"V4_REASONING_SHA256 = {hashlib.sha256(policy).hexdigest()!r}\n"
        + definitions.replace("__V4_CURRENT_TASK__", "duma-v4-current-definitions")
        + "\n# %%\n"
        + policy.decode().replace("__V4_LOW_TASK__", task)
    )
    compile(source, str(output), "exec")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(source)
    serialized = json.dumps(protocol.model_dump(), indent=2) + "\n"
    if protocol_output.exists() and protocol_output.read_text() != serialized:
        raise FileExistsError("Refuse to replace an existing configuration")
    protocol_output.write_text(serialized)
    print(
        json.dumps(
            {
                "task": task,
                "protocol_hash": protocol.fingerprint,
                "policy_sha256": hashlib.sha256(policy).hexdigest(),
                "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("preflight", "solo", "dual"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--protocol-output",
        type=Path,
        default=Path(__file__).with_name("protocol.full.v4.gpt63.json"),
    )
    args = parser.parse_args()
    build(args.phase, args.output, args.protocol_output)
