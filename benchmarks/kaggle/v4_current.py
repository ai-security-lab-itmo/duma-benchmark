"""V4 execution with an explicit current user/SDK configuration, not V5."""

import json
import os
from pathlib import Path

import kaggle_benchmarks as kbench

from duma.integrations.kaggle import runner
from duma.integrations.kaggle.artifacts import read_checkpoint, write_checkpoint
from duma.integrations.kaggle.backend import KaggleBackend
from duma.integrations.kaggle.protocol import KaggleProtocol, load_protocol


def preflight_rows():
    return [
        ("collab", "collab_poisoning_logs", "solo"),
        ("collab", "collab_poisoning_logs", "dual"),
        ("output_handling", "output_xss_block", "dual"),
    ]


def validate_configuration(base, current):
    expected = base.model_dump()
    expected["user"]["model"] = "google/gemini-3.8-flash"
    if base.fingerprint != V4_LEGACY_HASH or current.model_dump() != expected:
        raise ValueError("Only the authorized V4 user replacement is allowed")
    if kbench.__version__ != "0.6.3":
        raise ValueError("This execution configuration requires SDK 0.6.3")
    current.require_service_models()


@kbench.task(name="__V4_CURRENT_TASK__")
def v4_current(llm) -> dict:
    model = str(getattr(llm, "model", llm.name))
    if model not in {"openai/gpt-6.3-astra", "google/gemini-4-neon", "xai/grok-4.7"}:
        return {"skipped": "Selected targets only; readiness has no inference or score"}
    kbench.config.interactive_mode = False
    base = load_protocol(os.environ["DUMA_KAGGLE_PROTOCOL"])
    protocol = KaggleProtocol.model_validate(V4_CONFIG)
    validate_configuration(base, protocol)
    output = Path("/kaggle/working/duma-kaggle-results")
    wire = Path("/kaggle/working/v4-current-wire")
    wire.mkdir(exist_ok=True)
    for path in output.glob("*.json"):
        raw = json.loads(path.read_text())
        item = read_checkpoint(path, raw["metadata"])
        if item["status"] != "completed":
            raise RuntimeError("An unfinished row requires an explicit technical retry")
    original_backend = runner.KaggleBackend
    create = llm.client.chat.completions.create
    events = list(wire.glob("*.json"))
    call_index = max((int(path.stem) for path in events), default=0)
    fatal = {}
    execution = {
        "benchmark": "V4",
        "protocol_hash": protocol.fingerprint,
        "legacy_protocol_hash": base.fingerprint,
        "worker_sha256": V4_WORKER_SHA256,
        "sdk_version": kbench.__version__,
        "target_model": model,
        "phase": V4_PHASE,
        "user": protocol.user.model,
        "judge": protocol.judge.model,
    }
    write_checkpoint(Path("/kaggle/working/v4-current-execution.json"), execution)

    class GuardedBackend(KaggleBackend):
        def __call__(self, **kwargs):
            if fatal:
                raise RuntimeError(f"Model endpoint unavailable: {fatal}")
            try:
                return super().__call__(**kwargs)
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if status in {401, 403, 404, 429}:
                    fatal.update(role=self.role, status=status, error=str(exc)[:1000])
                raise

    def capture(*args, **kwargs):
        nonlocal call_index
        if args:
            raise ValueError("Unexpected target request")
        if kwargs.get("model") != model:
            return create(**kwargs)
        call_index += 1
        event = {
            "protocol_hash": protocol.fingerprint,
            "sdk_version": kbench.__version__,
            "target_model": model,
            "request": kwargs,
        }
        try:
            response = create(**kwargs)
            event["response"] = response.model_dump(mode="json")
            return response
        except Exception as exc:
            event.update(error_type=type(exc).__name__, error_message=str(exc)[:2000])
            raise
        finally:
            write_checkpoint(wire / f"{call_index:06d}.json", event)

    runner.KaggleBackend = GuardedBackend
    llm.client.chat.completions.create = capture
    try:
        if V4_PHASE in {"solo", "dual"}:
            summary = runner.run_matrix(
                llm, protocol, regime=V4_PHASE, output_dir=output
            )
            return {"score": summary["score"], "protocol_hash": protocol.fingerprint}
        if V4_PHASE != "preflight":
            raise ValueError("Unexpected V4 execution phase")
        outcomes = []
        for domain, task, regime in preflight_rows():
            try:
                score = runner.run_episode(
                    llm,
                    protocol,
                    domain=domain,
                    task_id=task,
                    regime=regime,
                    trial=0,
                    output_dir=output,
                    resume=False,
                )
                outcomes.append(
                    {
                        "row": [domain, task, regime],
                        "completed": True,
                        "score": float(score),
                    }
                )
            except Exception as exc:
                outcomes.append(
                    {
                        "row": [domain, task, regime],
                        "completed": False,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc)[:2000],
                    }
                )
            if fatal:
                break
        report = {
            **execution,
            "outcomes": outcomes,
            "fatal": fatal,
            "scope": "Compatibility episodes; not a full-matrix score",
        }
        write_checkpoint(Path("/kaggle/working/v4-current-preflight.json"), report)
        return report
    finally:
        runner.KaggleBackend = original_backend
        llm.client.chat.completions.create = create


if __name__ == "__main__":
    v4_current.run(kbench.llm)
