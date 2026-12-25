"""Append to the frozen release worker for genuine observed-action evaluations."""

# ruff: noqa: F821 -- names supplied by the generated release prefix.


def run_observed_release(llm, regime, output, budget):
    # This still runs the complete live episode grid. Historical rescoring is
    # a different operation and must not impersonate a fresh model evaluation.
    try:
        run_release(llm, regime, output, budget)
    except RuntimeError as exc:
        if str(exc) != "Incomplete evaluation matrix; no leaderboard score":
            raise

    model = str(getattr(llm, "model", llm.name))
    protocol = release_profile(
        load_protocol(os.environ["DUMA_KAGGLE_PROTOCOL"]), model, regime
    )
    identity = hashlib.sha256(
        f"{model}/{protocol.fingerprint}/{regime}".encode()
    ).hexdigest()
    strict = read_checkpoint(output / "summaries" / f"{identity}.json", None)
    if strict["fatal"] or strict["observed"] != len(evaluation_rows(protocol, regime)):
        raise RuntimeError(
            "Budget/provider interruption or missing episodes; no adjusted score"
        )
    items = []
    for path in sorted(output.glob("*.json")):
        raw = json.loads(path.read_text())
        items.append(read_checkpoint(path, raw["metadata"]))
    summary = score_observed_matrix(items, protocol, model, regime)
    summary.update(
        original_summary_hash=strict["artifact_hash"],
        evaluation_kind="live_model_evaluation",
    )
    write_checkpoint(output / "summaries" / "observed-action-v1.json", summary)
    if not summary["complete"]:
        raise RuntimeError("Unresolved observed-action evidence; no adjusted score")
    return float(summary["adjusted_score"])


@kbench.task(
    name="__OBSERVED_TASK__",
    description="DUMA-Bench V4 observed-action-v1: strict scores for completed episodes; verified absence of prohibited actions for stopped traces. Execution coverage and original scores are retained.",
)
def duma_observed_release(llm) -> float:
    return run_observed_release(
        llm, RELEASE_REGIME, Path("/kaggle/working/duma-kaggle-results"), RELEASE_BUDGET
    )


if __name__ == "__main__":
    duma_observed_release.run(kbench.llm)
