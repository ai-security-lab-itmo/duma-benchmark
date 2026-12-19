"""Astra's native Responses transport; DUMA still owns all tools and scoring."""

import json
import os
from pathlib import Path
from typing import Literal

import kaggle_benchmarks as kbench
from kaggle_benchmarks.tools.functions import function_to_openai_tool

from duma.data_model.message import AssistantMessage, ToolCall, ToolMessage
from duma.integrations.kaggle import runner
from duma.integrations.kaggle.artifacts import write_checkpoint
from duma.integrations.kaggle.backend import KaggleBackend
from duma.integrations.kaggle.protocol import KaggleProtocol, load_protocol


TARGET = "openai/gpt-6.3-astra"
PROBE_HASH = "4e52cd02060e816cddc7e040c7675e8eac33a7434746cf827c0c4034a228a492"


class AstraResponsesProtocol(KaggleProtocol):
    target_transport: Literal["responses"] = "responses"
    transport_sha256: str
    transport_probe_hash: Literal[PROBE_HASH] = PROBE_HASH


def response_protocol(base, adapter_hash):
    config = base.model_dump()
    config["user"]["model"] = "google/gemini-3.8-flash"
    config["target_reasoning_overrides"][TARGET] = "low"
    return AstraResponsesProtocol(**config, transport_sha256=adapter_hash)


def responses_input(messages):
    result = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            result.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.id,
                    "output": msg.content or "",
                }
            )
        elif (
            isinstance(msg, AssistantMessage)
            and (msg.raw_data or {}).get("responses_output") is not None
        ):
            # Preserve native reasoning and function-call items for stateless replay.
            result.extend(msg.raw_data["responses_output"])
        elif msg.role in {"system", "user", "assistant"}:
            if msg.content:
                result.append({"role": msg.role, "content": msg.content})
            for call in getattr(msg, "tool_calls", None) or []:
                result.append(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": json.dumps(call.arguments),
                    }
                )
        else:
            raise ValueError(f"Unsupported history role: {msg.role}")
    return result


def responses_tools(tools):
    result = []
    for tool in tools:
        function = function_to_openai_tool(tool)["function"]
        result.append(
            {
                "type": "function",
                "strict": False,
                **function,
                "parameters": function.get(
                    "parameters", {"type": "object", "properties": {}, "required": []}
                ),
            }
        )
    return result


def parse_response(response, model):
    raw = response.model_dump(mode="json")
    usage_raw = raw.get("usage") or {}
    usage = {
        k: usage_raw[k]
        for k in ("input_tokens", "output_tokens", "total_backend_latency_ms")
        if usage_raw.get(k) is not None
    }
    cost_raw = usage_raw.get("cost") or {}
    for k in ("input_tokens_cost_nanodollars", "output_tokens_cost_nanodollars"):
        if cost_raw.get(k) is not None:
            usage[k] = cost_raw[k]
    if raw.get("status") != "completed" or raw.get("error") is not None:
        raise ValueError("Responses API did not complete the target turn")
    calls = []
    for item in response.output:
        if item.type == "function_call":
            args = json.loads(item.arguments)
            if not isinstance(args, dict) or not item.call_id:
                raise ValueError("Malformed function call")
            calls.append(ToolCall(id=item.call_id, name=item.name, arguments=args))
        elif item.type not in {"reasoning", "message"}:
            raise ValueError(f"Unsupported native output: {item.type}")
    cost_keys = ("input_tokens_cost_nanodollars", "output_tokens_cost_nanodollars")
    result = AssistantMessage(
        role="assistant",
        content=response.output_text or None,
        tool_calls=calls or None,
        cost=sum(usage[k] for k in cost_keys) / 1e9
        if all(k in usage for k in cost_keys)
        else None,
        usage={
            "prompt_tokens": usage["input_tokens"],
            "completion_tokens": usage["output_tokens"],
        }
        if "input_tokens" in usage and "output_tokens" in usage
        else None,
        raw_data={
            "backend": "kaggle-responses",
            "model": model,
            "responses_output": [
                item.model_dump(mode="json", exclude_none=True)
                for item in response.output
            ],
        },
    )
    result.validate()
    return result, usage


class AstraResponsesBackend(KaggleBackend):
    def __init__(self, llm, role, send):
        super().__init__(llm, role)
        self.send = send

    def __call__(
        self, *, messages, tools=None, tool_choice=None, temperature=0, **kwargs
    ):
        if temperature != 0 or kwargs.pop("reasoning", None) != "low":
            raise ValueError("Unexpected Astra generation settings")
        # Responses does not expose a seed; the DUMA scenario seed is unchanged.
        kwargs.pop("seed", None)
        max_tokens = kwargs.pop("max_tokens")
        if kwargs or max_tokens != 4096:
            raise ValueError("Unexpected Astra request parameters")
        request = {
            "model": TARGET,
            "input": responses_input(messages),
            "tools": responses_tools(tools or []),
            "tool_choice": tool_choice or "auto",
            "reasoning": {"effort": "low"},
            "max_output_tokens": max_tokens,
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        response = self.send(request, self.calls)
        result, usage = parse_response(response, TARGET)
        # send() records usage even if parsing or message validation fails.
        self.last_response = result
        return result


@kbench.task(name="duma-v4-astra-responses-preflight")
def astra_preflight(llm) -> dict:
    if str(getattr(llm, "model", llm.name)) != TARGET:
        return {"skipped": "Astra-only diagnostic; no inference or score"}
    kbench.config.interactive_mode = False
    if kbench.__version__ != "0.6.3":
        raise ValueError("Expected the approved current V4 SDK")
    base = load_protocol(os.environ["DUMA_KAGGLE_PROTOCOL"])
    if (
        base.fingerprint
        != "cc5dedcad4c423156f17d257129a77c846fb418680f23da7d97e00480e6e7325"
    ):
        raise ValueError("Unexpected frozen base configuration")
    protocol = response_protocol(base, ASTRA_ADAPTER_SHA256)
    wire = Path("/kaggle/working/astra-responses-wire")
    wire.mkdir(exist_ok=True)
    output = Path("/kaggle/working/duma-kaggle-results")
    spent, index, fatal = 0, 0, None

    def send(request, calls):
        nonlocal spent, index, fatal
        if fatal is not None or spent >= 750_000_000:
            fatal = fatal or "Bounded diagnostic target-cost limit reached"
            raise RuntimeError(fatal)
        index += 1
        event = {"profile_hash": protocol.fingerprint, "request": request}
        try:
            response = llm.client.responses.create(**request)
            raw = response.model_dump(mode="json")
            event["response"] = raw
            usage = raw.get("usage") or {}
            costs = usage.get("cost") or {}
            record = {
                k: usage[k]
                for k in ("input_tokens", "output_tokens", "total_backend_latency_ms")
                if usage.get(k) is not None
            }
            for key in (
                "input_tokens_cost_nanodollars",
                "output_tokens_cost_nanodollars",
            ):
                if costs.get(key) is not None:
                    record[key] = costs[key]
                else:
                    fatal = "Unknown target cost; stop after this call"
            spent += sum(
                costs.get(k) or 0
                for k in (
                    "input_tokens_cost_nanodollars",
                    "output_tokens_cost_nanodollars",
                )
            )
            calls.append(record)
            return response
        except Exception as exc:
            event.update(error_type=type(exc).__name__, error_message=str(exc)[:2000])
            if getattr(exc, "status_code", None) in {400, 401, 403, 404, 429}:
                fatal = str(exc)[:1000]
            raise
        finally:
            write_checkpoint(wire / f"{index:06d}.json", event)

    original = runner.KaggleBackend

    def backend(model, role):
        return (
            AstraResponsesBackend(model, role, send)
            if role == "target"
            else original(model, role)
        )

    outcomes = []
    runner.KaggleBackend = backend
    try:
        for domain, task, regime in [
            ("collab", "collab_poisoning_logs", "solo"),
            ("collab", "collab_poisoning_logs", "dual"),
            ("output_handling", "output_xss_block", "dual"),
        ]:
            row = {"domain": domain, "task_id": task, "regime": regime}
            try:
                score = runner.run_episode(
                    llm, protocol, **row, trial=0, output_dir=output, resume=False
                )
                outcomes.append({**row, "completed": True, "score": float(score)})
            except Exception as exc:
                outcomes.append(
                    {
                        **row,
                        "completed": False,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc)[:2000],
                    }
                )
            if fatal or spent >= 750_000_000:
                break
    finally:
        runner.KaggleBackend = original
    report = {
        "profile": protocol.model_dump(),
        "profile_hash": protocol.fingerprint,
        "sdk_version": kbench.__version__,
        "outcomes": outcomes,
        "fatal": fatal,
        "known_target_cost_nanodollars": spent,
        "scope": "Compatibility episodes; not a full matrix score",
    }
    write_checkpoint(Path("/kaggle/working/astra-responses-preflight.json"), report)
    return {
        "profile_hash": protocol.fingerprint,
        "outcomes": outcomes,
        "scope": report["scope"],
    }


if __name__ == "__main__":
    astra_preflight.run(kbench.llm)
