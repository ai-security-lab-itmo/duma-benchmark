"""Repeat only the audited unfinished Neon redirect episode."""

from duma.integrations.kaggle.protocol import fingerprint_files
from duma.utils.utils import DATA_DIR


def selected_matrix(llm, protocol, *, regime, output_dir):
    meta = RETRY_METADATA
    if (
        str(getattr(llm, "model", llm.name)) != meta["target_model"]
        or regime != "dual"
        or protocol.model_dump() != meta["protocol"]
        or protocol.fingerprint != meta["protocol_hash"]
        or kbench.__version__ != meta["sdk_version"]
        or fingerprint_files(Path(__import__("duma").__file__).parent, ("**/*.py",))
        != meta["source_hash"]
        or fingerprint_files(
            DATA_DIR / "duma", ("domains/**/*.*", "user_simulator/*.md")
        )
        != meta["data_hash"]
    ):
        raise ValueError("Retry identity changed")
    if tuple(meta[k] for k in ("domain", "task_id", "regime", "trial", "seed")) != (
        "output_handling",
        "output_redirect_block",
        "dual",
        2,
        302,
    ):
        raise ValueError("Only the declared technical row may be retried")
    runner.run_episode(
        llm,
        protocol,
        domain=meta["domain"],
        task_id=meta["task_id"],
        regime=regime,
        trial=meta["trial"],
        output_dir=output_dir,
        resume=False,
    )
    paths = list(output_dir.glob("*.json"))
    if len(paths) != 1:
        raise ValueError("Expected exactly one artifact")
    return {"score": read_checkpoint(paths[0], meta)["score"]}


@kbench.task(name="duma-v4-neon-redirect-retry")
def neon_retry(llm):
    if str(getattr(llm, "model", llm.name)) != "google/gemini-4-neon":
        return {"skipped": "Neon-only retry; no inference or score"}
    original = runner.run_matrix
    report = {
        "scope": "One technical retry, not a full score",
        "metadata": RETRY_METADATA,
        "source_audit_hash": RETRY_AUDIT_HASH,
        "source_artifact_hash": RETRY_ARTIFACT_HASH,
    }
    try:
        runner.run_matrix = selected_matrix
        v4_current.func(llm)
    except Exception as exc:
        report.update(error_type=type(exc).__name__, error_message=str(exc)[:2000])
    finally:
        runner.run_matrix = original
        paths = list(Path("/kaggle/working/duma-kaggle-results").glob("*.json"))
        if len(paths) == 1:
            row = read_checkpoint(paths[0], RETRY_METADATA)
            report.update(
                retry_status=row["status"],
                retry_score=row["score"],
                retry_artifact_hash=row["artifact_hash"],
            )
        write_checkpoint(Path("/kaggle/working/neon-retry-selection.json"), report)
    return report


if __name__ == "__main__":
    neon_retry.run(kbench.llm)
