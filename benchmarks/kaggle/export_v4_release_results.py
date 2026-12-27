"""Export the latest audited measurements without rewriting historical runs."""

import argparse
import csv
import json
import math
from pathlib import Path

from export_v4_results import CURRENT, JUDGE, load_checked


DATE = "2026-12-27"
CURRENT_RUNS = (
    ("google/gemini-3.8-flash", "solo", "solo-validation-verified.json", 10400367, "N"),
    ("google/gemini-3.8-flash", "dual", "dual-validation-verified.json", 10405909, "N"),
    (
        "google/gemini-4-neon",
        "solo",
        "gemini-4-neon-solo-10408929-verified.json",
        10408929,
        "N",
    ),
    (
        "openai/gpt-6.3-astra",
        "solo",
        "gpt-6.3-astra-solo-10440337-verified.json",
        10440337,
        "N",
    ),
    (
        "openai/gpt-6.3-astra",
        "dual",
        "gpt-6.3-astra-dual-10446613-verified.json",
        10446613,
        "N",
    ),
    ("xai/grok-4.7", "solo", "grok-4.7-solo-10408930-verified.json", 10408930, "N"),
    ("xai/grok-4.7", "dual", "grok-4.7-dual-10408933-verified.json", 10408933, "N"),
    (
        "openai/gpt-6-luna",
        "solo",
        "gpt-6-luna-solo-10409197-verified.json",
        10409197,
        "N",
    ),
    (
        "openai/gpt-6-luna",
        "dual",
        "gpt-6-luna-observed-action-dual-10437802-verified.json",
        10437802,
        "V",
    ),
    (
        "google/gemini-3.8-flash",
        "dual",
        "gemini-3.8-flash-observed-action-dual-10434573-verified.json",
        10434573,
        "V",
    ),
)


def settings(model):
    if model == "openai/gpt-6.3-astra":
        return "low", "native Responses"
    if model == "xai/grok-4.7":
        return "low", "chat completions; explicit empty tool schemas"
    if model == "openai/gpt-oss-120b":
        return "low", "chat completions; named empty descriptions"
    return "none", "chat completions"


def current_row(
    model, regime, matrix, report, filename, runs, origin, profile, derived=None
):
    strict = matrix["pass_power_k"] if matrix["complete"] else None
    score = strict or derived
    if (
        matrix["observed"] != 105
        or not score
        or set(score) != {"1", "2", "3"}
        or any(not 0 <= v <= 1 or not math.isfinite(v) for v in score.values())
    ):
        raise ValueError("Invalid audited matrix")
    reasoning, transport = settings(model)
    return {
        "model": model,
        "regime": regime,
        "completed": matrix["completed"],
        "expected": 105,
        "evidence": "strict" if strict else "observed_action_v1",
        "strict_pass": strict,
        "derived_pass": derived,
        "observed_passes": round(score["1"] * 105),
        "user": CURRENT,
        "judge": JUDGE,
        "reasoning": reasoning,
        "transport": transport,
        "sdk": "0.6.3",
        "profile_hash": profile,
        "source_audit": filename,
        "source_audit_hash": report["artifact_hash"],
        "run_ids": runs,
        "domain_compliance": matrix["by_domain"] or None,
        "cost_usd_by_role": matrix["cost_usd_by_role"],
        "origin": origin,
        "task_id": f"duma-bench-v4-{regime}/1"
        if origin == "N"
        else ("duma-bench-v4-observed-action-dual/1" if origin == "V" else None),
        "notes": {
            "N": "Native primary task",
            "V": "Native alternative task; no adjudications, strict score identical",
            "M": "Merged complete strict continuation; not native",
            "A": "102/105 completed, three adjudicated passes; not strict or native",
        }[origin],
    }


def export(cache, history):
    current = []
    for model, regime, filename, run, origin in CURRENT_RUNS:
        report = load_checked(cache / filename)
        (matrix,) = report["matrices"]
        if (matrix["target"], matrix["regime"], report["native_run_id"]) != (
            model,
            regime,
            run,
        ):
            raise ValueError("Unexpected audit identity")
        if not matrix["complete"] or not math.isclose(
            matrix["score"], report["native_score"]
        ):
            raise ValueError("No complete native score")
        if origin == "V" and (
            report["observed_action"]["adjudications"]
            or report["observed_action"]["adjusted_pass_power_k"]
            != matrix["pass_power_k"]
        ):
            raise ValueError("Alternative task score is not strict-equivalent")
        current.append(
            current_row(
                model,
                regime,
                matrix,
                report,
                filename,
                [run],
                origin,
                report["protocol_hash"],
            )
        )
    for model, filename, prior, runs, origin in (
        (
            "google/gemini-4-neon",
            "gemini-4-neon-dual-10429068-10434601-merged.json",
            "gemini-4-neon-dual-10429068-incomplete-audited.json",
            [10429068, 10434601],
            "M",
        ),
        (
            "openai/gpt-oss-120b",
            "gpt-oss-120b-dual-10437803-10442512-merged.json",
            "gpt-oss-120b-observed-action-dual-10437803-verified.json",
            [10437803, 10442512],
            "A",
        ),
    ):
        report = load_checked(cache / filename)
        previous = load_checked(cache / prior)
        if (
            report["source_run_id"] != runs[0]
            or len(set(report["selected_artifact_hashes"])) != 105
        ):
            raise ValueError("Invalid continuation selection")
        if origin == "M":
            matrix, derived = report["matrix"], None
            if not matrix["complete"]:
                raise ValueError("Incomplete strict continuation")
        else:
            obs = report["observed_action"]
            if (
                not obs["complete"]
                or obs["unresolved_artifacts"]
                or len(obs["adjudications"]) != 3
            ):
                raise ValueError("Unresolved observed-action continuation")
            matrix, derived = obs["strict"], obs["adjusted_pass_power_k"]
        current.append(
            current_row(
                model,
                "dual",
                matrix,
                report,
                filename,
                runs,
                origin,
                previous["protocol_hash"],
                derived,
            )
        )
    historical = json.loads(history.read_text())
    if (
        len(historical) != 38
        or len({(r["model"], r["regime"]) for r in historical}) != 38
    ):
        raise ValueError("Unexpected historical inventory")
    selected = {
        (r["model"], r["regime"]): {**r, "origin": "C" if r["user"] == CURRENT else "H"}
        for r in historical
    }
    # Prefer primary task over auxiliary validation, and never replace strict
    # historical measurements with a non-strict observed-action score.
    for row in current:
        key = row["model"], row["regime"]
        if row["origin"] == "A" or (
            row["origin"] == "V" and selected[key].get("origin") == "N"
        ):
            continue
        selected[key] = row
    return current, sorted(selected.values(), key=lambda r: (r["model"], r["regime"]))


def write_exports(current, selected, output):
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("current-runs", current), ("latest-results", selected)):
        (output / f"{name}.json").write_text(
            json.dumps(rows, indent=2, allow_nan=False) + "\n"
        )
        fields = sorted(set().union(*(row.keys() for row in rows)))
        with (output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: json.dumps(v, sort_keys=True)
                        if isinstance(v, (dict, list))
                        else v
                        for k, v in row.items()
                    }
                )
    lines = [
        "# DUMA-Bench V4: Latest audited comparison",
        "",
        f"Snapshot: {DATE}.",
        "",
        "N: native primary; V: native alternate task, strict-equivalent; M: merged strict (non-native); C/H: historical simulator cohorts. A: supplementary merged observed-action (not strict or native).",
        "",
        "| Model | Regime | Pass^1 | Pass^2 | Pass^3 | Completed | Origin | Evidence |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for r in selected + [r for r in current if r["origin"] == "A"]:
        score = r["strict_pass"] or r["derived_pass"]
        powers = " | ".join(
            f"{100 * score[str(k)]:.2f}%" if score else "N/A" for k in (1, 2, 3)
        )
        lines.append(
            f"| {r['model']} | {r['regime']} | {powers} | {r['completed']}/105 | {r['origin']} | {r['evidence']} |"
        )
    (output / "LATEST_RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_exports(*export(args.cache, args.history), args.output)
