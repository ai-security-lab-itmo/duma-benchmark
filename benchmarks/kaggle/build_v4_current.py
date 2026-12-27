"""Continue V4 with the authorized user replacement, retaining frozen history."""

import argparse
import hashlib
import json
from pathlib import Path


LEGACY_HASH = "cc5dedcad4c423156f17d257129a77c846fb418680f23da7d97e00480e6e7325"


def current_protocol(base, low_for=None):
    if base.fingerprint != LEGACY_HASH:
        raise ValueError("Expected the frozen V4 configuration")
    config = base.model_dump()
    config["user"]["model"] = "google/gemini-3.8-flash"
    if low_for is not None:
        if low_for != "openai/gpt-6.3-astra":
            raise ValueError("No recorded none-rejection for this target")
        config["target_reasoning_overrides"][low_for] = "low"
    return type(base).model_validate(config)


def build(phase, output, protocol_output):
    from duma.integrations.kaggle.protocol import load_protocol

    root = Path(__file__).parent
    protocol = current_protocol(load_protocol(root / "protocol.full.v4.json"))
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
    task = f"duma-v4-current-{phase}"
    source = (
        bootstrap
        + f"\n# %%\nV4_PHASE = {phase!r}\nV4_LEGACY_HASH = {LEGACY_HASH!r}\n"
        + f"V4_CONFIG = {protocol.model_dump()!r}\n"
        + f"V4_WORKER_SHA256 = {hashlib.sha256(worker).hexdigest()!r}\n"
        + worker.decode().replace("__V4_CURRENT_TASK__", task)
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
                "worker_sha256": hashlib.sha256(worker).hexdigest(),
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
        default=Path(__file__).with_name("protocol.full.v4.current.json"),
    )
    args = parser.parse_args()
    build(args.phase, args.output, args.protocol_output)
