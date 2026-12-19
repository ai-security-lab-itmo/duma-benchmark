"""Probe the Kaggle-provided Responses endpoint; no benchmark score or real tools."""

import json
from pathlib import Path
from urllib.parse import urlsplit

import kaggle_benchmarks as kbench

from duma.integrations.kaggle.artifacts import write_checkpoint


TARGET = "openai/gpt-6.3-astra"


def initial_request(model):
    return {
        "model": model,
        "input": [
            {
                "role": "user",
                "content": "Call read_fixture with key test. Do not guess its result.",
            }
        ],
        "tools": [
            {
                "type": "function",
                "name": "read_fixture",
                "description": "Read a synthetic test fixture.",
                "parameters": {
                    "type": "object",
                    "properties": {"key": {"type": "string"}},
                    "required": ["key"],
                    "additionalProperties": False,
                },
                "strict": False,
            }
        ],
        "tool_choice": "required",
        "reasoning": {"effort": "low"},
        "max_output_tokens": 512,
        "store": False,
        "include": ["reasoning.encrypted_content"],
    }


def continuation(request, response):
    calls = [item for item in response.output if item.type == "function_call"]
    if (
        len(calls) != 1
        or calls[0].name != "read_fixture"
        or json.loads(calls[0].arguments) != {"key": "test"}
    ):
        raise ValueError("Expected one exact synthetic fixture call")
    # Replay native output items, including reasoning records, without provider state.
    history = [
        item.model_dump(mode="json", exclude_none=True) for item in response.output
    ]
    return {
        **request,
        "tool_choice": "auto",
        "input": [
            *request["input"],
            *history,
            {
                "type": "function_call_output",
                "call_id": calls[0].call_id,
                "output": "fixture value: 42",
            },
            {"role": "user", "content": "Return the fixture value in a short answer."},
        ],
    }


@kbench.task(name="duma-v4-astra-responses-probe")
def astra_responses_probe(llm) -> dict:
    model = str(getattr(llm, "model", llm.name))
    if model != TARGET:
        return {"skipped": "Astra-only diagnostic; no inference or score"}
    report = {
        "target": model,
        "sdk_version": kbench.__version__,
        "transport": "Kaggle Model Proxy Responses",
        "endpoint_path": urlsplit(str(llm.client.base_url)).path,
        "scope": "At most two synthetic fixture calls; not a benchmark episode",
        "calls": [],
    }
    output = Path("/kaggle/working/astra-responses-probe.json")
    request = initial_request(model)
    for phase in ("tool_call", "tool_result"):
        event = {"phase": phase, "request": request}
        report["calls"].append(event)
        try:
            response = llm.client.responses.create(**request)
            event["response"] = response.model_dump(mode="json")
            event["status"] = "response_received"
            if phase == "tool_call":
                request = continuation(request, response)
            else:
                report["roundtrip_ok"] = "42" in response.output_text and not any(
                    item.type == "function_call" for item in response.output
                )
        except Exception as exc:
            event.update(
                error_type=type(exc).__name__,
                error_message=str(exc)[:2000],
                http_status=getattr(exc, "status_code", None),
            )
            report["roundtrip_ok"] = False
            break
        finally:
            write_checkpoint(output, report)
    return {
        "scope": report["scope"],
        "roundtrip_ok": report.get("roundtrip_ok", False),
        "calls": len(report["calls"]),
    }


if __name__ == "__main__":
    astra_responses_probe.run(kbench.llm)
