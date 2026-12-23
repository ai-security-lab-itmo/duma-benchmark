"""Build immutable adapter-based full Astra or single-row Neon continuation."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

from duma.integrations.kaggle.artifacts import read_checkpoint


ROOT = Path(__file__).parent


def build(phase, output, old=None, audit=None):
    bootstrap = (
        (ROOT / "hosted_pilot.py")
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
    if phase == "neon-retry":
        source = read_checkpoint(old, json.loads(old.read_text())["metadata"])
        prior = read_checkpoint(audit, None)
        if (
            source["status"] != "technical_error"
            or source["score"] is not None
            or source["artifact_hash"]
            != "08cbeb41e13ee4cccaf3ea08ef3c9167e88b80794b3e448a155de7d3f6da4058"
            or prior["artifact_hash"]
            != "649268c66363b48078565aaa32e003dc87c78249b63479e532777ac620aebadb"
            or source["artifact_hash"]
            not in {x["artifact_hash"] for x in prior["checkpoints"]}
        ):
            raise ValueError("Unexpected retry source")
        adapter = (ROOT / "v4_current.py").read_bytes()
        sha = hashlib.sha256(adapter).hexdigest()
        if sha != prior["worker_sha256"]:
            raise ValueError("Measured worker changed")
        config = source["metadata"]["protocol"]
        fragment = f"V4_PHASE = 'dual'\nV4_LEGACY_HASH = 'cc5dedcad4c423156f17d257129a77c846fb418680f23da7d97e00480e6e7325'\nV4_CONFIG = {config!r}\nV4_WORKER_SHA256 = {sha!r}\n"
        fragment += (
            adapter.decode()
            .rsplit('\nif __name__ == "__main__":', 1)[0]
            .replace("__V4_CURRENT_TASK__", "duma-v4-neon-definition")
        )
        fragment += f"\n# %%\nRETRY_METADATA = {source['metadata']!r}\nRETRY_AUDIT_HASH = {prior['artifact_hash']!r}\nRETRY_ARTIFACT_HASH = {source['artifact_hash']!r}\n"
        fragment += (ROOT / "neon_redirect_retry.py").read_text()
        task = "duma-v4-neon-redirect-retry"
    elif phase in {"grok-preflight", "grok-low", "grok-solo", "grok-dual"}:
        from duma.integrations.kaggle.protocol import load_protocol

        adapter = (ROOT / "v4_current.py").read_bytes()
        sha = hashlib.sha256(adapter).hexdigest()
        if sha != "ea82d948629b105ef8b902d2effbdd987484bb230ba9f023e1ecc1c2d9acb5fa":
            raise ValueError("Measured V4 worker changed")
        worker = (ROOT / "grok_parameters.py").read_bytes()
        config = load_protocol(ROOT / "protocol.full.v4.current.json").model_dump()
        task = "duma-v4-grok-parameters-preflight"
        fragment = f"V4_PHASE = 'preflight'\nV4_LEGACY_HASH = 'cc5dedcad4c423156f17d257129a77c846fb418680f23da7d97e00480e6e7325'\nV4_CONFIG = {config!r}\nV4_WORKER_SHA256 = {sha!r}\nGROK_ADAPTER_SHA256 = {hashlib.sha256(worker).hexdigest()!r}\n"
        fragment += (
            adapter.decode()
            .rsplit('\nif __name__ == "__main__":', 1)[0]
            .replace("__V4_CURRENT_TASK__", "duma-v4-grok-definition")
        )
        if phase != "grok-preflight":
            if (
                hashlib.sha256(worker).hexdigest()
                != "afde6347c316babc4fcfb1c9e130a74e3937f6fd2d67179e6e56cbbf76d77590"
            ):
                raise ValueError("Measured Grok transport changed")
            policy = (ROOT / "grok_low.py").read_bytes()
            task = "duma-v4-grok-low-preflight"
            fragment += "\n# %%\n" + worker.decode().rsplit(
                '\nif __name__ == "__main__":', 1
            )[0].replace(
                "duma-v4-grok-parameters-preflight",
                "duma-v4-grok-parameters-definition",
            )
            fragment += (
                f"\n# %%\nGROK_LOW_SHA256 = {hashlib.sha256(policy).hexdigest()!r}\n"
            )
            if phase == "grok-low":
                fragment += policy.decode()
            else:
                task = f"duma-v4-{phase}"
                regime = phase.removeprefix("grok-")
                fragment = fragment.replace(
                    "V4_PHASE = 'preflight'", f"V4_PHASE = {regime!r}", 1
                )
                fragment += (
                    policy.decode()
                    .rsplit('\nif __name__ == "__main__":', 1)[0]
                    .replace(
                        "duma-v4-grok-low-preflight", "duma-v4-grok-low-definition"
                    )
                )
                guard_source = (ROOT / "astra_responses_full.py").read_text()
                guard = next(
                    n
                    for n in ast.parse(guard_source).body
                    if isinstance(n, ast.ClassDef) and n.name == "SpendGuard"
                )
                full = (ROOT / "grok_full.py").read_bytes()
                budget = 2_000_000_000 if regime == "solo" else 3_800_000_000
                fragment += f"\n# %%\nGROK_FULL_SHA256 = {hashlib.sha256(full).hexdigest()!r}\nGROK_BUDGET_NANODOLLARS = {budget!r}\n"
                fragment += (
                    ast.get_source_segment(guard_source, guard)
                    + "\n\n"
                    + full.decode().replace("__GROK_FULL_TASK__", task)
                )
                fragment += "\n"
        else:
            fragment += "\n# %%\n" + worker.decode()
    else:
        adapter = (ROOT / "astra_responses_v4.py").read_bytes()
        sha = hashlib.sha256(adapter).hexdigest()
        if sha != "ab8499288dac94e73038835f4d5a5d86bf1ffd72c59951995b355ac1f0c68ec0":
            raise ValueError("Measured Responses adapter changed")
        worker = (ROOT / "astra_responses_full.py").read_bytes()
        worker_sha = hashlib.sha256(worker).hexdigest()
        regime = "dual" if phase == "astra-resume" else phase
        task = f"duma-v4-astra-responses-{regime}"
        budget = 1_800_000_000 if phase == "astra-resume" else 7_500_000_000
        fragment = f"ASTRA_ADAPTER_SHA256 = {sha!r}\nASTRA_REGIME = {regime!r}\nASTRA_FULL_SHA256 = {worker_sha!r}\nASTRA_BUDGET_NANODOLLARS = {budget!r}\n"
        fragment += adapter.decode().rsplit('\nif __name__ == "__main__":', 1)[0]
        if phase == "astra-resume":
            from audit_astra_full import load_items, select_pending
            from audit_astra_responses import load_profile

            prior = read_checkpoint(audit, None)
            rows = select_pending(load_items(old), load_profile(), prior)
            if worker_sha != prior["worker_sha256"]:
                raise ValueError("Measured Astra worker changed")
            resume = (ROOT / "astra_resume.py").read_bytes()
            fragment += "\n# %%\n" + worker.decode().rsplit(
                '\nif __name__ == "__main__":', 1
            )[0].replace("__ASTRA_FULL_TASK__", "duma-v4-astra-full-definition")
            fragment += f"\n# %%\nASTRA_RESUME_ROWS = {rows!r}\nASTRA_RESUME_AUDIT = {prior['artifact_hash']!r}\nASTRA_RESUME_SHA256 = {hashlib.sha256(resume).hexdigest()!r}\n"
            fragment += resume.decode()
            task = "duma-v4-astra-dual-resume"
        else:
            fragment += "\n# %%\n" + worker.decode().replace(
                "__ASTRA_FULL_TASK__", task
            )
    content = bootstrap + "\n# %%\n" + fragment
    compile(content, str(output), "exec")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content)
    print(
        json.dumps(
            {
                "task": task,
                "adapter_sha256": sha,
                "source_sha256": hashlib.sha256(content.encode()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=(
            "solo",
            "dual",
            "neon-retry",
            "grok-preflight",
            "grok-low",
            "grok-solo",
            "grok-dual",
            "astra-resume",
        ),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--old", type=Path)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    build(args.phase, args.output, args.old, args.audit)
