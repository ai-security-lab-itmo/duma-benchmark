"""Hosted continuation for just the one unresolved GPT-OSS episode."""

# ruff: noqa: F821 -- names supplied by the generated release prefix.

from duma.integrations.kaggle.artifacts import checksum
from duma.integrations.kaggle.protocol import fingerprint_files


@kbench.task(name="duma-v4-oss-release-resume-10437803")
def oss_release_resume(llm) -> dict:
    model = str(getattr(llm, "model", llm.name))
    if model != OSS_SELECTION["target"]:
        return {"scope": "Readiness only; no inference or score"}
    if checksum(OSS_SELECTION) != OSS_SELECTION["artifact_hash"]:
        raise ValueError("Invalid continuation selection")
    profile = release_profile(
        load_protocol(os.environ["DUMA_KAGGLE_PROTOCOL"]), model, "dual"
    )
    profile.validate_data(DATA_DIR)
    profile.require_service_models()
    if (
        profile.fingerprint != OSS_SELECTION["profile_hash"]
        or kbench.__version__ != OSS_SELECTION["sdk_version"]
        or fingerprint_files(Path(__import__("duma").__file__).parent, ("**/*.py",))
        != OSS_SELECTION["source_hash"]
        or fingerprint_files(
            DATA_DIR / "duma", ("domains/**/*.*", "user_simulator/*.md")
        )
        != OSS_SELECTION["data_hash"]
    ):
        raise ValueError("Frozen continuation identity mismatch")
    expected = {
        (r["domain"], r["task_id"], r["trial"], r["seed"])
        for r in evaluation_rows(profile, "dual")
    }
    preserved = {tuple(r["key"]) for r in OSS_SELECTION["preserved"]}
    pending = {
        (r["domain"], r["task_id"], r["trial"], r["seed"])
        for r in OSS_SELECTION["pending"]
    }
    if (
        len(preserved) != 104
        or len(OSS_SELECTION["pending"]) != 1
        or pending != {("collab", "collab_poisoning_logs", 0, 300)}
        or preserved & pending
        or preserved | pending != expected
    ):
        raise ValueError("Continuation must execute exactly one unresolved row")
    kbench.config.interactive_mode = False
    output = Path("/kaggle/working/duma-kaggle-results")
    output.mkdir(exist_ok=True)
    wire = output.parent / "release-wire"
    wire.mkdir(exist_ok=True)
    if any(output.glob("*.json")) or any(wire.glob("*.json")):
        raise ValueError("Existing continuation artifacts")
    guard = SpendGuard(OSS_BUDGET)
    errors = []
    write_checkpoint(output.parent / "oss-resume-selection.json", OSS_SELECTION.copy())
    (row,) = OSS_SELECTION["pending"]
    with release_transport(llm, profile, guard, wire):
        try:
            runner.run_episode(
                llm,
                profile,
                output_dir=output,
                resume=False,
                **{k: v for k, v in row.items() if k != "seed"},
            )
        except Exception as exc:
            errors.append({**row, "error_type": type(exc).__name__})
    attempts = [
        read_checkpoint(p, json.loads(p.read_text())["metadata"])
        for p in sorted(output.glob("*.json"))
    ]
    summary = {
        "scope": "One-row continuation only; not a new full model evaluation",
        "selection_hash": OSS_SELECTION["artifact_hash"],
        "worker_sha256": OSS_RESUME_SHA,
        "attempt_hashes": sorted(x["artifact_hash"] for x in attempts),
        "completed": sum(x["status"] == "completed" for x in attempts),
        "fatal": guard.fatal,
        "recorded_spend_nanodollars": guard.spent,
        "errors": errors,
    }
    write_checkpoint(output.parent / "oss-resume-summary.json", summary)
    return {"scope": summary["scope"], "completed": summary["completed"]}


if __name__ == "__main__":
    oss_release_resume.run(kbench.llm)
