"""Full V4 matrix using the previously measured Responses adapter definitions."""

import hashlib

from duma.integrations.kaggle.artifacts import read_checkpoint
from duma.integrations.kaggle.metrics import aggregate, evaluation_rows
from duma.utils.utils import DATA_DIR


def record_usage(raw):
    usage = raw.get("usage") or {}
    record = {
        k: usage[k]
        for k in ("input_tokens", "output_tokens", "total_backend_latency_ms")
        if usage.get(k) is not None
    }
    record.update(
        {
            k: v
            for k, v in (usage.get("cost") or {}).items()
            if k in {"input_tokens_cost_nanodollars", "output_tokens_cost_nanodollars"}
            and v is not None
        }
    )
    return record


class SpendGuard:
    def __init__(self, budget):
        self.budget = budget
        self.spent = 0
        self.fatal = None

    def check(self):
        if self.fatal or self.spent >= self.budget:
            self.fatal = self.fatal or "Free-quota reservation limit reached"
            raise RuntimeError(self.fatal)

    def record(self, calls):
        for call in calls:
            values = [
                call.get(k)
                for k in (
                    "input_tokens_cost_nanodollars",
                    "output_tokens_cost_nanodollars",
                )
            ]
            if any(v is None for v in values):
                self.fatal = self.fatal or "Unknown inference cost"
            else:
                self.spent += sum(values)

    def error(self, exc):
        if getattr(exc, "status_code", None) in {401, 403, 404, 429}:
            self.fatal = str(exc)[:1000]


@kbench.task(name="__ASTRA_FULL_TASK__")
def astra_full(llm):
    if str(getattr(llm, "model", llm.name)) != TARGET:
        return {"skipped": "Astra-only matrix; no inference or score"}
    if kbench.__version__ != "0.6.3":
        raise ValueError("Unexpected SDK")
    kbench.config.interactive_mode = False
    base = load_protocol(os.environ["DUMA_KAGGLE_PROTOCOL"])
    if (
        base.fingerprint
        != "cc5dedcad4c423156f17d257129a77c846fb418680f23da7d97e00480e6e7325"
    ):
        raise ValueError("Unexpected frozen base configuration")
    protocol = response_protocol(base, ASTRA_ADAPTER_SHA256)
    if (
        protocol.fingerprint
        != "f363d717b1801d1f206e503b35c5465abc9327965b367480456ad42c2b1144a6"
    ):
        raise ValueError("Measured native profile changed")
    protocol.validate_data(DATA_DIR)
    protocol.require_service_models()
    if {protocol.user.model, protocol.judge.model} - kbench.llms.keys():
        raise ValueError("Pinned services unavailable")
    output = Path("/kaggle/working/duma-kaggle-results")
    output.mkdir(exist_ok=True)
    wire = Path("/kaggle/working/astra-responses-wire")
    wire.mkdir(exist_ok=True)
    if any(output.glob("*.json")) or any(wire.glob("*.json")):
        raise RuntimeError("Existing attempts require an explicit audited resume")
    guard = SpendGuard(ASTRA_BUDGET_NANODOLLARS)
    execution = {
        "profile": protocol.model_dump(),
        "profile_hash": protocol.fingerprint,
        "sdk_version": kbench.__version__,
        "regime": ASTRA_REGIME,
        "adapter_sha256": ASTRA_ADAPTER_SHA256,
        "worker_sha256": ASTRA_FULL_SHA256,
        "budget_nanodollars": guard.budget,
        "preflight_audit_hash": "016be2219448bcea0edba8ab8a2ff8f98d642a673c2dbe9ee4b4a2529a2fe1fc",
    }
    write_checkpoint(Path("/kaggle/working/astra-full-execution.json"), execution)
    index = 0

    def send(request, calls):
        nonlocal index
        guard.check()
        index += 1
        event = {"profile_hash": protocol.fingerprint, "request": request}
        try:
            response = llm.client.responses.create(**request)
            raw = response.model_dump(mode="json")
            event["response"] = raw
            record = record_usage(raw)
            calls.append(record)
            guard.record([record])
            return response
        except Exception as exc:
            event.update(error_type=type(exc).__name__, error_message=str(exc)[:2000])
            guard.error(exc)
            raise
        finally:
            write_checkpoint(wire / f"{index:06d}.json", event)

    original = runner.KaggleBackend

    class ServiceBackend(original):
        def __call__(self, **kwargs):
            guard.check()
            before = len(self.calls)
            try:
                return super().__call__(**kwargs)
            except Exception as exc:
                guard.error(exc)
                raise
            finally:
                guard.record(self.calls[before:])

    def backend(model, role):
        return (
            AstraResponsesBackend(model, role, send)
            if role == "target"
            else ServiceBackend(model, role)
        )

    errors = []
    runner.KaggleBackend = backend
    try:
        for row in evaluation_rows(protocol, ASTRA_REGIME):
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
    finally:
        runner.KaggleBackend = original
    items = []
    for path in output.glob("*.json"):
        raw = json.loads(path.read_text())
        items.append(read_checkpoint(path, raw["metadata"]))
    summary = aggregate(items, protocol, TARGET, ASTRA_REGIME)
    summary.update(
        errors=errors, fatal=guard.fatal, recorded_spend_nanodollars=guard.spent
    )
    reports = output / "summaries"
    reports.mkdir(exist_ok=True)
    name = hashlib.sha256(
        f"{TARGET}/{protocol.fingerprint}/{ASTRA_REGIME}".encode()
    ).hexdigest()
    write_checkpoint(reports / f"{name}.json", summary)
    if not summary["complete"]:
        raise RuntimeError("Incomplete Astra matrix; no final score")
    return {"score": summary["score"], "profile_hash": protocol.fingerprint}


if __name__ == "__main__":
    astra_full.run(kbench.llm)
