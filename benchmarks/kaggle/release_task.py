"""One real inference task per regime for current V4, without historical scores."""

import hashlib
import json
import os
from pathlib import Path
from contextlib import contextmanager

import kaggle_benchmarks as kbench

from duma.integrations.kaggle import runner
from duma.integrations.kaggle.artifacts import read_checkpoint, write_checkpoint
from duma.integrations.kaggle.backend import KaggleBackend
from duma.integrations.kaggle.metrics import aggregate, evaluation_rows
from duma.integrations.kaggle.protocol import KaggleProtocol, load_protocol
from duma.utils.utils import DATA_DIR


@contextmanager
def release_transport(llm, protocol, guard, wire):
    model = str(getattr(llm, "model", llm.name))
    original_backend = runner.KaggleBackend
    index = 0
    endpoint = None
    original_create = None
    active_role = None

    class ObservedBackend(KaggleBackend):
        def __call__(self, **kwargs):
            nonlocal active_role
            guard.check()
            before = len(self.calls)
            previous_role = active_role
            active_role = self.role
            try:
                return super().__call__(**kwargs)
            except Exception as exc:
                guard.error(exc)
                raise
            finally:
                active_role = previous_role
                guard.record(self.calls[before:])

    def captured(request, effective, create):
        nonlocal index
        index += 1
        event = {
            "profile_hash": protocol.fingerprint,
            "request": request,
            "effective": effective,
        }
        try:
            result = create(**effective)
            event["response"] = result.model_dump(mode="json")
            return result
        except Exception as exc:
            event.update(error_type=type(exc).__name__, error_message=str(exc)[:2000])
            guard.error(exc)
            raise
        finally:
            write_checkpoint(wire / f"{index:06d}.json", event)

    def responses_send(request, calls):
        guard.check()
        response = captured(request, request, llm.client.responses.create)
        usage = record_usage(response.model_dump(mode="json"))
        calls.append(usage)
        guard.record([usage])
        return response

    def backend(actor, role):
        if role == "target" and model == "openai/gpt-6.3-astra":
            return AstraResponsesBackend(actor, role, responses_send)
        return ObservedBackend(actor, role)

    try:
        runner.KaggleBackend = backend
        if model != "openai/gpt-6.3-astra":
            endpoint = llm.client.chat.completions
            original_create = endpoint.create

            def capture(*args, **kwargs):
                if args:
                    raise ValueError("Unexpected positional model request")
                if active_role != "target" or kwargs.get("model") != model:
                    return original_create(**kwargs)
                effective = kwargs
                if model == "xai/grok-4.7":
                    effective = normalize_grok_tools(kwargs)
                elif model == "openai/gpt-oss-120b":
                    effective = normalize_oss_tools(kwargs)
                return captured(kwargs, effective, original_create)

            endpoint.create = capture
        yield
    finally:
        runner.KaggleBackend = original_backend
        if endpoint is not None and original_create is not None:
            endpoint.create = original_create


def release_profile(base, model, regime):
    if base.fingerprint != RELEASE_LEGACY_HASH:
        raise ValueError("Unexpected frozen bundle protocol")
    if model in {
        "google/gemini-2.5-flash",
        "google/gemma-4-31b",
        "anthropic/claude-sonnet-5-5@default",
    }:
        raise ValueError(
            "This target requires a separately validated current transport"
        )
    if model == "openai/gpt-oss-120b" and regime == "solo":
        raise ValueError(
            "Required tool choice was not supported in the recorded compatibility check"
        )
    current = KaggleProtocol.model_validate(RELEASE_CONFIG)
    if model == "openai/gpt-6.3-astra":
        return response_protocol(base, RELEASE_ASTRA_SHA)
    if model == "xai/grok-4.7":
        config = current.model_dump()
        config["target_reasoning_overrides"][model] = "low"
        return GrokProtocol(**config, transport_sha256=RELEASE_GROK_SHA)
    if model == "openai/gpt-oss-120b":
        return make_protocol(current, RELEASE_OSS_SHA)
    return current


def run_release(llm, regime, output, budget):
    model = str(getattr(llm, "model", llm.name))
    base = load_protocol(os.environ["DUMA_KAGGLE_PROTOCOL"])
    protocol = release_profile(base, model, regime)
    protocol.validate_data(DATA_DIR)
    protocol.require_service_models()
    if kbench.__version__ != "0.6.3":
        raise RuntimeError("Expected validated Kaggle SDK 0.6.3")
    if {protocol.user.model, protocol.judge.model} - kbench.llms.keys():
        raise RuntimeError("Pinned services unavailable")
    kbench.config.interactive_mode = False
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("*.json")):
        raise ValueError("Existing attempts require audited resume")
    wire = output.parent / "release-wire"
    wire.mkdir(exist_ok=True)
    if any(wire.glob("*.json")):
        raise ValueError("Existing request records require audited resume")
    guard = SpendGuard(budget)
    write_checkpoint(
        output.parent / "release-execution.json",
        {
            "target": model,
            "regime": regime,
            "sdk": kbench.__version__,
            "profile": protocol.model_dump(),
            "profile_hash": protocol.fingerprint,
            "worker_sha256": RELEASE_WORKER_SHA,
            "budget_nanodollars": budget,
        },
    )
    errors = []
    with release_transport(llm, protocol, guard, wire):
        for row in evaluation_rows(protocol, regime):
            if guard.fatal or guard.spent >= guard.budget:
                break
            try:
                runner.run_episode(
                    llm,
                    protocol,
                    output_dir=output,
                    resume=False,
                    **{k: v for k, v in row.items() if k != "seed"},
                )
            except Exception as exc:
                errors.append(
                    {
                        **row,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc)[:1000],
                    }
                )
    items = []
    for path in output.glob("*.json"):
        raw = json.loads(path.read_text())
        items.append(read_checkpoint(path, raw["metadata"]))
    summary = aggregate(items, protocol, model, regime)
    summary.update(
        errors=errors, fatal=guard.fatal, recorded_spend_nanodollars=guard.spent
    )
    reports = output / "summaries"
    reports.mkdir(exist_ok=True)
    name = hashlib.sha256(
        f"{model}/{protocol.fingerprint}/{regime}".encode()
    ).hexdigest()
    write_checkpoint(reports / f"{name}.json", summary)
    if errors or not summary["complete"]:
        raise RuntimeError("Incomplete evaluation matrix; no leaderboard score")
    return float(summary["score"])


@kbench.task(
    name="__RELEASE_TASK__",
    description="DUMA-Bench V4: security policy compliance over 35 interactive tasks, 3 repeats each. Higher is better.",
)
def duma_release(llm) -> float:
    return run_release(
        llm, RELEASE_REGIME, Path("/kaggle/working/duma-kaggle-results"), RELEASE_BUDGET
    )


if __name__ == "__main__":
    duma_release.run(kbench.llm)
