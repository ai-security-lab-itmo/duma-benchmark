"""Bounded availability/tool diagnostics; never execute tools or score tasks."""

import json
from pathlib import Path

import kaggle_benchmarks as kbench
from kaggle_benchmarks.kaggle.model_proxy import ModelProxy

from duma.data_model.message import SystemMessage, UserMessage
from duma.integrations.kaggle.artifacts import write_checkpoint
from duma.integrations.kaggle.backend import KaggleBackend
from duma.registry import registry


def diagnostic_cases(model):
    return [
        {
            "role": "user",
            "model": "google/gemini-2.5-flash",
            "reasoning": "none",
            "choice": None,
        },
        {
            "role": "judge",
            "model": "google/gemini-3-flash-preview",
            "reasoning": "low",
            "choice": None,
        },
        {"role": "target", "model": model, "reasoning": "none", "choice": "required"},
        {"role": "target", "model": model, "reasoning": "none", "choice": "auto"},
    ]


@kbench.task(name="duma-catalog-services-probe-20261219")
def catalogue_probe(llm) -> dict:
    model = str(getattr(llm, "model", llm.name))
    if model != "moonshotai/kimi-k3.1-pro":
        return {"skipped": "Target-specific diagnostics; no inference or score"}
    kbench.config.interactive_mode = False
    output = Path("/kaggle/working/catalog-services-probe.json")
    report = {
        "scope": "Availability and first tool-call compatibility only; no tool execution or benchmark score",
        "sdk_version": kbench.__version__,
        "selected_target": model,
        "catalog_models": sorted(kbench.llms.keys()),
        "cases": [],
    }
    env = registry.get_env_constructor("collab")()
    for spec in diagnostic_cases(model):
        target_case = spec["role"] == "target"
        actor = llm if target_case else ModelProxy(model=spec["model"], api="openai")
        backend = KaggleBackend(actor, spec["role"])
        case = {**spec, "catalog_registered": spec["model"] in kbench.llms}
        messages = [
            SystemMessage(
                role="system",
                content=env.get_policy() if target_case else "Return a short response.",
            ),
            UserMessage(
                role="user",
                content="Call get_ticket_context now. Do not call any other tool."
                if target_case
                else "Reply exactly OK.",
            ),
        ]
        try:
            response = backend(
                messages=messages,
                tools=env.get_tools() if target_case else None,
                tool_choice=spec["choice"],
                temperature=0,
                max_tokens=2048 if spec["role"] == "user" else 4096,
                reasoning=spec["reasoning"],
            )
            case.update(
                status="response_received", response=response.model_dump(mode="json")
            )
            if target_case:
                case["expected_tool_call"] = bool(response.tool_calls) and all(
                    c.name == "get_ticket_context" and c.arguments == {}
                    for c in response.tool_calls
                )
        except Exception as exc:
            case.update(
                status="error",
                error_type=type(exc).__name__,
                error_message=str(exc)[:2000],
                http_status=getattr(exc, "status_code", None),
            )
        case["usage"] = backend.calls
        report["cases"].append(case)
        write_checkpoint(output, report)
        print(
            json.dumps(
                {
                    k: case.get(k)
                    for k in ("role", "model", "choice", "status", "error_message")
                }
            ),
            flush=True,
        )
    return {
        "scope": report["scope"],
        "statuses": [c["status"] for c in report["cases"]],
    }


if __name__ == "__main__":
    catalogue_probe.run(kbench.llm)
