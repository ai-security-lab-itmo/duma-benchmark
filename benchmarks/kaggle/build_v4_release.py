"""Build the two numeric, inference-only release tasks from frozen source."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parent


def definitions(name, names, renames=None):
    source = (ROOT / name).read_text()
    nodes = [
        n
        for n in ast.parse(source).body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names
    ]
    if {n.name for n in nodes} != set(names):
        raise ValueError(f"Missing frozen definitions: {name}")
    for node in nodes:
        if renames and node.name in renames:
            node.name = renames[node.name]
    return "\n\n".join(ast.unparse(n) for n in nodes)


def build(regime, budget, output, scoring="strict"):
    if not 0 < budget <= 9_000_000_000:
        raise ValueError("Use a positive bounded spend guard below the daily quota")
    if scoring not in {"strict", "observed-action-v1"}:
        raise ValueError("Unknown scoring version")
    worker = (ROOT / "release_task.py").read_bytes()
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

    def sha(name):
        return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()

    identities = {
        "RELEASE_ASTRA_SHA": sha("astra_responses_v4.py"),
        "RELEASE_GROK_SHA": sha("grok_parameters.py"),
        "RELEASE_OSS_SHA": sha("gptoss_compat_preflight.py"),
    }
    if (
        identities["RELEASE_ASTRA_SHA"]
        != "ab8499288dac94e73038835f4d5a5d86bf1ffd72c59951995b355ac1f0c68ec0"
        or identities["RELEASE_GROK_SHA"]
        != "afde6347c316babc4fcfb1c9e130a74e3937f6fd2d67179e6e56cbbf76d77590"
    ):
        raise ValueError("Measured adapter changed")
    config = json.loads((ROOT / "protocol.full.v4.current.json").read_text())
    constants = {
        **identities,
        "RELEASE_LEGACY_HASH": "cc5dedcad4c423156f17d257129a77c846fb418680f23da7d97e00480e6e7325",
        "RELEASE_CONFIG": config,
        "RELEASE_REGIME": regime,
        "RELEASE_BUDGET": budget,
        "RELEASE_WORKER_SHA": hashlib.sha256(worker).hexdigest(),
        "TARGET": "openai/gpt-6.3-astra",
        "PROBE_HASH": "4e52cd02060e816cddc7e040c7675e8eac33a7434746cf827c0c4034a228a492",
    }
    task = (
        f"duma-bench-v4-{regime}"
        if scoring == "strict"
        else f"duma-bench-v4-observed-action-{regime}"
    )
    code = bootstrap + "\n# %%\n"
    code += "from copy import deepcopy\nfrom typing import Literal\nfrom kaggle_benchmarks.tools.functions import function_to_openai_tool\nfrom duma.data_model.message import AssistantMessage, ToolCall, ToolMessage\nfrom duma.integrations.kaggle.backend import KaggleBackend\nfrom duma.integrations.kaggle.protocol import KaggleProtocol\n"
    code += "\n".join(f"{k} = {v!r}" for k, v in constants.items()) + "\n\n"
    code += (
        definitions(
            "astra_responses_v4.py",
            {
                "AstraResponsesProtocol",
                "response_protocol",
                "responses_input",
                "responses_tools",
                "parse_response",
                "AstraResponsesBackend",
            },
        )
        + "\n\n"
    )
    code += (
        definitions("astra_responses_full.py", {"record_usage", "SpendGuard"}) + "\n\n"
    )
    code += (
        definitions(
            "grok_parameters.py",
            {"GrokProtocol", "normalize_tools"},
            {"normalize_tools": "normalize_grok_tools"},
        )
        + "\n\n"
    )
    code += (
        definitions(
            "gptoss_compat_preflight.py",
            {"GPTOSSProtocol", "make_protocol", "normalize_tools"},
            {"normalize_tools": "normalize_oss_tools"},
        )
        + "\n\n# %%\n"
    )
    if scoring == "strict":
        code += worker.decode().replace("__RELEASE_TASK__", task)
    else:
        code += worker.decode().split("\n@kbench.task(", 1)[0] + "\n\n# %%\n"
        code += "from duma.data_model.message import ToolMessage, UserMessage\n"
        code += (
            (ROOT / "observed_action_scoring.py")
            .read_text()
            .replace(
                "from audit_gemma_full import replayable_messages",
                definitions("audit_gemma_full.py", {"replayable_messages"}),
            )
        )
        code += "\n\n# %%\n"
        code += (
            (ROOT / "release_observed_task.py")
            .read_text()
            .replace("__OBSERVED_TASK__", task)
        )
    compile(code, str(output), "exec")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(code)
    print(
        json.dumps(
            {
                "task": task,
                "source_sha256": hashlib.sha256(code.encode()).hexdigest(),
                "budget_nanodollars": budget,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=("solo", "dual"), required=True)
    parser.add_argument("--budget-nanodollars", type=int, default=9_000_000_000)
    parser.add_argument(
        "--scoring", choices=("strict", "observed-action-v1"), default="strict"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.regime, args.budget_nanodollars, args.output, args.scoring)
