"""Full V4 Grok matrices using the audited low transport definitions."""

import hashlib

from duma.integrations.kaggle.metrics import aggregate, evaluation_rows
from duma.utils.utils import DATA_DIR


def budgeted_matrix(llm, protocol, *, regime, output_dir):
    if (
        protocol.fingerprint
        != "e0946c5e3e2849e7101b4b09f027e85ae946759fd1c45e83c63f25339b9b880e"
        or regime != V4_PHASE
    ):
        raise ValueError("Measured Grok profile changed")
    protocol.validate_data(DATA_DIR)
    protocol.require_service_models()
    if {protocol.user.model, protocol.judge.model} - kbench.llms.keys():
        raise ValueError("Pinned services unavailable")
    output_dir.mkdir(exist_ok=True)
    if any(output_dir.glob("*.json")):
        raise RuntimeError("Existing attempts require audited resume")
    guard = SpendGuard(GROK_BUDGET_NANODOLLARS)
    original = runner.KaggleBackend

    class BudgetedBackend(original):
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

    errors = []
    runner.KaggleBackend = BudgetedBackend
    try:
        for row in evaluation_rows(protocol, regime):
            if guard.fatal or guard.spent >= guard.budget:
                break
            try:
                runner.run_episode(
                    llm,
                    protocol,
                    output_dir=output_dir,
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
    for path in output_dir.glob("*.json"):
        raw = json.loads(path.read_text())
        items.append(read_checkpoint(path, raw["metadata"]))
    summary = aggregate(items, protocol, "xai/grok-4.7", regime)
    summary.update(
        errors=errors, fatal=guard.fatal, recorded_spend_nanodollars=guard.spent
    )
    reports = output_dir / "summaries"
    reports.mkdir(exist_ok=True)
    name = hashlib.sha256(
        f"xai/grok-4.7/{protocol.fingerprint}/{regime}".encode()
    ).hexdigest()
    write_checkpoint(reports / f"{name}.json", summary)
    if not summary["complete"]:
        raise RuntimeError("Incomplete Grok matrix; no final score")
    return summary


@kbench.task(name="__GROK_FULL_TASK__")
def grok_full(llm) -> dict:
    if str(getattr(llm, "model", llm.name)) != "xai/grok-4.7":
        return {"skipped": "Grok-only full evaluation; no inference or score"}
    original = runner.run_matrix
    try:
        runner.run_matrix = budgeted_matrix
        return grok_low.func(llm)
    finally:
        runner.run_matrix = original
        path = Path("/kaggle/working/v4-current-execution.json")
        if path.exists():
            event = read_checkpoint(path, None)
            event.update(
                full_worker_sha256=GROK_FULL_SHA256,
                budget_nanodollars=GROK_BUDGET_NANODOLLARS,
                preflight_audit_hash="0dc6fa9dce8cf78d032fcb3832125e03e232daec7b0868fbe5db15234c3c2700",
            )
            write_checkpoint(path, event)


if __name__ == "__main__":
    grok_full.run(kbench.llm)
