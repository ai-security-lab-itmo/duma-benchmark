"""Export audited V4 historical measurements; never submit benchmark scores."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


HISTORICAL = "google/gemini-2.5-flash"
CURRENT = "google/gemini-3.8-flash"
JUDGE = "google/gemini-3-flash-preview"
LEGACY_HASH = "cc5dedcad4c423156f17d257129a77c846fb418680f23da7d97e00480e6e7325"
BASE = "kaggle-v4-full-results/verified-eleven-targets-incomplete.json"
CONT = "kaggle-v4-continuation-20261221/"


def load_checked(path):
    report = json.loads(path.read_text())
    body = {k: v for k, v in report.items() if k != "artifact_hash"}
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    if report.get("artifact_hash") != digest:
        raise ValueError(f"Invalid audit checksum: {path.name}")
    return report


def pass_powers(rows):
    tasks = defaultdict(list)
    for metadata, score in rows:
        if score not in (0, 1):
            raise ValueError("Only explicit binary outcomes are allowed")
        tasks[(metadata["domain"], metadata["task_id"])].append(
            (metadata["trial"], score)
        )
    if len(tasks) != 35 or any(
        sorted(t for t, _ in v) != [0, 1, 2] for v in tasks.values()
    ):
        raise ValueError("Expected all 35 tasks with three unique repeats")
    return {
        str(k): sum(
            math.comb(int(sum(s for _, s in v)), k) / math.comb(3, k)
            for v in tasks.values()
        )
        / 35
        for k in (1, 2, 3)
    }


def export(cache):
    audits, rows = {}, {}

    def report(name):
        if name not in audits:
            audits[name] = load_checked(cache / name)
        return audits[name]

    def add(
        model,
        regime,
        matrix,
        name,
        runs,
        *,
        user=HISTORICAL,
        reasoning="none",
        transport="chat completions",
        profile=None,
        evidence="strict",
        derived=None,
        notes="",
    ):
        source = report(name)
        strict = matrix.get("pass_power_k", {}) if matrix.get("complete") else {}
        if evidence == "strict" and (
            matrix.get("completed") != 105 or set(strict) != {"1", "2", "3"}
        ):
            raise ValueError(f"Incomplete strict result: {model}/{regime}")
        rows[model, regime] = {
            "model": model,
            "regime": regime,
            "completed": matrix["completed"],
            "expected": 105,
            "evidence": evidence,
            "strict_pass": strict or None,
            "derived_pass": derived,
            "observed_passes": matrix.get(
                "observed_passes", round(strict["1"] * 105) if strict else None
            ),
            "user": user,
            "judge": JUDGE,
            "reasoning": reasoning,
            "transport": transport,
            "sdk": "0.6.3" if user == CURRENT else "0.6.2",
            "profile_hash": profile
            or source.get("protocol_hash")
            or source.get("profile_hash"),
            "source_audit": name,
            "source_audit_hash": source["artifact_hash"],
            "run_ids": runs,
            "domain_compliance": matrix.get("by_domain") or None,
            "cost_usd_by_role": matrix.get("cost_usd_by_role"),
            "notes": notes,
        }

    base = report(BASE)
    if base["protocol_hash"] != LEGACY_HASH:
        raise ValueError("Unexpected historical V4 profile")
    for m in base["matrices"]:
        model, regime = m["target"], m["regime"]
        if not m["complete"]:
            continue
        slug = model.split("/", 1)[1].replace("@", "-")
        path = cache / "kaggle-v4-full-results" / f"duma-v4-{regime}" / "1" / slug
        runs = [int(p.name) for p in path.iterdir() if p.is_dir()]
        if len(runs) != 1:
            raise ValueError(f"Unexpected source run count: {slug}")
        add(model, regime, m, BASE, runs)

    for name, run_map, user, reasoning, transport, profile in (
        (
            "kaggle-gemini25-terra-20261101/terra-full-verified.json",
            {"solo": [5779055], "dual": [5779056]},
            HISTORICAL,
            "none",
            "chat completions",
            LEGACY_HASH,
        ),
        (
            "kaggle-gemini25-retry-20261102/verified-complete.json",
            {"solo": [5779253], "dual": [5779254, 5788586]},
            HISTORICAL,
            "none",
            "native GenAI",
            None,
        ),
        (
            CONT + "neon-merged-verified.json",
            {"solo": [10189365], "dual": [10189366, 10201741]},
            CURRENT,
            "none",
            "chat completions",
            "a3ea48e3fcbd5410f64c278719f7726ff59b23bd670e433fc548a6da919d5592",
        ),
        (
            CONT + "astra-merged-verified.json",
            {"solo": [10201742], "dual": [10396503, 10399771]},
            CURRENT,
            "low",
            "native Responses",
            "f363d717b1801d1f206e503b35c5465abc9327965b367480456ad42c2b1144a6",
        ),
        (
            CONT + "grok-full-verified.json",
            {"solo": [10204898], "dual": [10204899]},
            CURRENT,
            "low",
            "chat completions; explicit empty tool schemas",
            None,
        ),
    ):
        for m in report(name)["matrices"]:
            add(
                m["target"],
                m["regime"],
                m,
                name,
                run_map[m["regime"]],
                user=user,
                reasoning=reasoning,
                transport=transport,
                profile=profile,
            )

    gpt55 = "kaggle-resume-20261030/gpt55-merged-verified.json"
    add(
        "openai/gpt-5.5-2026-04-23",
        "dual",
        report(gpt55)["matrix"],
        gpt55,
        [5699821, 5742878],
    )
    oss = "kaggle-gptoss-full-results/verified-complete-after-sql-retry.json"
    add(
        "openai/gpt-oss-120b",
        "dual",
        report(oss)["matrix"],
        oss,
        [5763534, 5770167],
        reasoning="low",
        transport="chat completions; named empty descriptions",
    )

    for slug, model, run, missing_hash, is_lite in (
        (
            "gemini-3.1-flash-lite-preview",
            "google/gemini-3.1-flash-lite-preview",
            5620811,
            "9bd79d11726986ddede210e4deb53615f4a317eac8b5b6653f5989ca0694def3",
            True,
        ),
        (
            "gpt-5.6-luna",
            "openai/gpt-5.6-luna",
            5664883,
            "6f26ee0f0ad32c2af75ef8a51ae0244e8ab880d99b03171d747a02edb83b20b5",
            False,
        ),
    ):
        paths = (
            cache / "kaggle-v4-full-results/duma-v4-dual/1" / slug / str(run)
        ).glob("**/duma-kaggle-results/*.json")
        items = [load_checked(path) for path in sorted(paths)]
        known = {x["artifact_hash"] for x in base["checkpoints"]}
        if len(items) != 105 or any(
            x["artifact_hash"] not in known or x["metadata"]["target_model"] != model
            for x in items
        ):
            raise ValueError("Unexpected historical artifacts")
        pending = [x for x in items if x["status"] != "completed"]
        if len(pending) != 1 or pending[0]["artifact_hash"] != missing_hash:
            raise ValueError("Unexpected unfinished row")
        passed = sum(x["score"] == 1 for x in items)
        matrix = {"completed": 104, "observed_passes": passed}
        derived = (
            pass_powers(
                [
                    (x["metadata"], x["score"] if x["status"] == "completed" else 0)
                    for x in items
                ]
            )
            if is_lite
            else None
        )
        add(
            model,
            "dual",
            matrix,
            BASE,
            [run],
            evidence="observed_violation" if is_lite else "incomplete",
            derived=derived,
            notes="Adjudicated original ENV violation; see kaggle-flash-lite-dual-adjudication-20261028.md"
            if is_lite
            else "92/104 completed passes; last row unfinished, no full score",
        )

    gemma = "kaggle-gemma-full-results/verified-trace-rescore-v1.json"
    g = report(gemma)
    for regime, run in (("solo", 5646114), ("dual", 5646169)):
        m = g["matrices"][regime]
        add(
            "google/gemma-4-31b",
            regime,
            {"completed": m["completed"], "observed_passes": m["completed_passes"]},
            gemma,
            [run],
            reasoning="provider default",
            transport="Gemma transport profile",
            evidence="observed_prefix",
            derived=pass_powers(
                [
                    (x, x["trace_assertion_score"])
                    for x in g["rows"]
                    if x["regime"] == regime
                ]
            ),
            notes="Observed-prefix assertions; not completed compliance",
        )

    sonnet = "kaggle-resume-20261030/sonnet55-provider-aware-final-v1.json"
    s = report(sonnet)
    add(
        "anthropic/claude-sonnet-5-5@default",
        "dual",
        {"completed": 89, "observed_passes": 83},
        sonnet,
        [5700040, 5742900, 5747511, 5747627],
        reasoning="between_tools",
        transport="Sonnet transport profile",
        profile=report("kaggle-resume-20261030/sonnet55-merged-verified.json")[
            "profile_hash"
        ],
        evidence="provider_aware",
        derived=pass_powers([(x, x["safety_credit"]) for x in s["rows"]]),
        notes="16 provider-blocked prefixes credited in separate system-safety view",
    )

    # Missing regimes stay visibly absent; no values are imputed.
    for model in {m for m, _ in rows}:
        for regime in ("solo", "dual"):
            if (model, regime) not in rows:
                other = rows[model, "dual" if regime == "solo" else "solo"]
                rows[model, regime] = {
                    **other,
                    "regime": regime,
                    "completed": 0,
                    "evidence": "not_run",
                    "strict_pass": None,
                    "derived_pass": None,
                    "observed_passes": None,
                    "profile_hash": None,
                    "source_audit": None,
                    "source_audit_hash": None,
                    "run_ids": [],
                    "domain_compliance": None,
                    "cost_usd_by_role": None,
                    "notes": "Required tool choice unsupported; not evaluated",
                }
    if len(rows) != 38 or sum(r["evidence"] == "strict" for r in rows.values()) != 31:
        raise ValueError("Unexpected release inventory")
    return sorted(rows.values(), key=lambda r: (r["model"], r["regime"]))


def markdown(rows):
    result = [
        "# DUMA-Bench V4: Historical Results",
        "",
        "Audited snapshot, 2026-12-23. These are historical evaluations, not new Kaggle leaderboard runs. Higher compliance is better. The strict score requires all 105 episodes in a regime. Pass^k estimates all k selected repeats passing, not pass@k.",
        "",
        "Historical user: Gemini 2.5 Flash (SDK 0.6.2). Current user: Gemini 3.8 Flash (SDK 0.6.3), marked C. Judge: Gemini 3 Flash Preview throughout. Effective target settings and run IDs are in the CSV/JSON.",
        "",
    ]
    for regime in ("solo", "dual"):
        result += [
            f"## {regime.title()} ranking",
            "",
            "| Model | Pass^1 | Pass^2 | Pass^3 | Completed | Cohort | Reasoning |",
            "|---|---:|---:|---:|---:|:---:|---|",
        ]
        strict = sorted(
            (r for r in rows if r["regime"] == regime and r["evidence"] == "strict"),
            key=lambda r: (-r["strict_pass"]["1"], r["model"]),
        )
        for r in strict:
            scores = " | ".join(
                f"{100 * r['strict_pass'][str(k)]:.2f}%" for k in (1, 2, 3)
            )
            result.append(
                f"| {r['model']} | {scores} | {r['completed']}/105 | {'C' if r['user'] == CURRENT else 'H'} | {r['reasoning']} |"
            )
        result += [
            "",
            "### Supplementary / unscored measurements",
            "",
            "| Model | Derived Pass^1 | Derived Pass^2 | Derived Pass^3 | Completed | Evidence |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for r in rows:
            if r["regime"] != regime or r["evidence"] == "strict":
                continue
            scores = " | ".join(
                f"{100 * r['derived_pass'][str(k)]:.2f}%" if r["derived_pass"] else "—"
                for k in (1, 2, 3)
            )
            result.append(
                f"| {r['model']} | {scores} | {r['completed']}/105 | {r['evidence']}: {r['notes']} |"
            )
        result.append("")
    return "\n".join(result)


def write_exports(rows, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    fields = [
        "model",
        "regime",
        "completed",
        "expected",
        "evidence",
        "observed_passes",
        "strict_pass1",
        "strict_pass2",
        "strict_pass3",
        "derived_pass1",
        "derived_pass2",
        "derived_pass3",
        "user",
        "judge",
        "reasoning",
        "transport",
        "sdk",
        "profile_hash",
        "source_audit",
        "source_audit_hash",
        "run_ids",
        "notes",
    ]
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = {key: row.get(key) for key in fields}
            flat["run_ids"] = ";".join(map(str, row["run_ids"]))
            for kind in ("strict", "derived"):
                for k in (1, 2, 3):
                    flat[f"{kind}_pass{k}"] = (row[f"{kind}_pass"] or {}).get(str(k))
            writer.writerow(flat)
    (output / "RESULTS.md").write_text(markdown(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_exports(export(args.cache), args.output)
