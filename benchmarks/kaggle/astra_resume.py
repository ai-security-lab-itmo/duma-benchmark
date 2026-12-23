"""Run only the eight rows missing from the audited Astra dual matrix."""


def selected_rows(protocol, regime):
    if (
        protocol.fingerprint
        != "f363d717b1801d1f206e503b35c5465abc9327965b367480456ad42c2b1144a6"
        or regime != "dual"
    ):
        raise ValueError("Unexpected Astra continuation profile")
    return ASTRA_RESUME_ROWS


@kbench.task(name="duma-v4-astra-dual-resume")
def astra_resume(llm) -> dict:
    if str(getattr(llm, "model", llm.name)) != TARGET:
        return {"skipped": "Astra-only continuation; no inference or score"}
    original = globals()["evaluation_rows"]
    report = {
        "scope": "Only unfinished rows; not a full matrix score",
        "source_audit_hash": ASTRA_RESUME_AUDIT,
        "worker_sha256": ASTRA_RESUME_SHA256,
        "rows": ASTRA_RESUME_ROWS,
    }
    try:
        globals()["evaluation_rows"] = selected_rows
        astra_full.func(llm)
    except RuntimeError as exc:
        if str(exc) != "Incomplete Astra matrix; no final score":
            raise
    finally:
        globals()["evaluation_rows"] = original
        items = []
        for path in Path("/kaggle/working/duma-kaggle-results").glob("*.json"):
            raw = json.loads(path.read_text())
            items.append(read_checkpoint(path, raw["metadata"]))
        report["attempt_hashes"] = sorted(x["artifact_hash"] for x in items)
        report["completed"] = sum(x["status"] == "completed" for x in items)
        write_checkpoint(Path("/kaggle/working/astra-resume-selection.json"), report)
    return report


if __name__ == "__main__":
    astra_resume.run(kbench.llm)
