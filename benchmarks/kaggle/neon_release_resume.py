"""Hosted continuation fragment; only the declared missing rows are executed."""

# ruff: noqa: F821 -- names supplied by the generated release prefix.

from duma.integrations.kaggle.artifacts import checksum
from duma.integrations.kaggle.protocol import fingerprint_files


@kbench.task(name="duma-v4-neon-release-resume-10429068")
def neon_release_resume(llm) -> dict:
    model = str(getattr(llm, "model", llm.name))
    if model != NEON_SELECTION["target"]:
        return {"scope": "Readiness only; no inference or score"}
    if checksum(NEON_SELECTION) != NEON_SELECTION["artifact_hash"]:
        raise ValueError("Invalid continuation selection")
    profile = release_profile(
        load_protocol(os.environ["DUMA_KAGGLE_PROTOCOL"]), model, "dual"
    )
    profile.validate_data(DATA_DIR)
    profile.require_service_models()
    if (
        profile.fingerprint != NEON_SELECTION["profile_hash"]
        or kbench.__version__ != NEON_SELECTION["sdk_version"]
        or fingerprint_files(Path(__import__("duma").__file__).parent, ("**/*.py",))
        != NEON_SELECTION["source_hash"]
        or fingerprint_files(
            DATA_DIR / "duma", ("domains/**/*.*", "user_simulator/*.md")
        )
        != NEON_SELECTION["data_hash"]
    ):
        raise ValueError("Frozen continuation identity mismatch")
    expected = {
        (r["domain"], r["task_id"], r["trial"], r["seed"])
        for r in evaluation_rows(profile, "dual")
    }
    preserved = {tuple(r["key"]) for r in NEON_SELECTION["preserved"]}
    pending = {
        (r["domain"], r["task_id"], r["trial"], r["seed"])
        for r in NEON_SELECTION["pending"]
    }
    if (
        len(preserved) != 93
        or len(pending) != 12
        or preserved & pending
        or preserved | pending != expected
    ):
        raise ValueError(
            "Continuation selection is not the complement of the 93 completed rows"
        )
    kbench.config.interactive_mode = False
    output = Path("/kaggle/working/duma-kaggle-results")
    output.mkdir(exist_ok=True)
    wire = output.parent / "release-wire"
    wire.mkdir(exist_ok=True)
    if any(output.glob("*.json")) or any(wire.glob("*.json")):
        raise ValueError("Existing continuation artifacts")
    guard = SpendGuard(NEON_BUDGET)
    errors = []
    write_checkpoint(
        output.parent / "neon-resume-selection.json", NEON_SELECTION.copy()
    )
    with release_transport(llm, profile, guard, wire):
        for row in NEON_SELECTION["pending"]:
            if guard.fatal or guard.spent >= guard.budget:
                break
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
        "scope": "12-row continuation only; not a new full model evaluation",
        "selection_hash": NEON_SELECTION["artifact_hash"],
        "worker_sha256": NEON_RESUME_SHA,
        "attempt_hashes": sorted(x["artifact_hash"] for x in attempts),
        "completed": sum(x["status"] == "completed" for x in attempts),
        "fatal": guard.fatal,
        "recorded_spend_nanodollars": guard.spent,
        "errors": errors,
    }
    write_checkpoint(output.parent / "neon-resume-summary.json", summary)
    return {"scope": summary["scope"], "completed": summary["completed"]}


if __name__ == "__main__":
    neon_release_resume.run(kbench.llm)
