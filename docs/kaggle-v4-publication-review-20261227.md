# V4 release review (2026-12-27)

## Reviewed release inventory

- Runtime Dataset `ivanblch/duma-bench-private-v4-runtime`, version 3;
  previous versions 1 and 2 were also downloaded and reviewed because changing
  Dataset visibility may expose version history. Version 3 has 39 files, all
  exactly matching the frozen runtime 0.1.3 bundle and two wrapper files.
  All three runtime manifests verify. The fictional CRM fixture is identical
  across all three versions (author attestation documented in the V3 review).
- Runtime v3 downloaded ZIP SHA-256:
  `4dc20b27c04c5502fd2dc933951585afbff72f8724ea11797e2a96e4f0e73edf`.
  Frozen bundle SHA-256:
  `9f5f1cc07f397f81c6c435af6600271aa2b7f475bb44572e18eeabbbd206c611`.
- Results Dataset `ivanblch/duma-bench-v4-historical-results`, version 2,
  contains 11 files exactly matching the staged files, including the updated
  card, 38 selected model/regime records and 12 recent audited records. The
  six original version-1 files also match the preserved historical snapshot.
  v2 downloaded ZIP SHA-256:
  `e496b141df212b2cd3aafcb6a1768c5b5d74232502fcf1f8479ebf718d5c5e2f`.
- Both primary tasks are frozen version 1 and attach only the runtime Dataset.
  Their backing notebooks have matching kernel IDs and exactly the same code
  as the previously audited generated task sources (ignoring blank lines and
  Jupytext cell markers). Live notebook pulls contain no saved code outputs,
  no extra data sources, and no GPU/TPU requirement.

| Regime | Backing notebook | Kernel ID | Pulled source SHA-256 |
| --- | --- | ---: | --- |
| Solo | `ivanblch/new-benchmark-task-f08c4` | 154348224 | `d445ae60fad9941a58aee3851ee870743f58be4fd1838741665fedef0bbd40d7` |
| Dual | `ivanblch/new-benchmark-task-dabe0` | 154497802 | `df31ac87929ef379c8a96dd77995ca4c2c89e5819e3bd4572ec8ac895fd0e2de` |

## Content and scoring review

The recursive content scan covered 416 archive/source elements (including
three runtime wheels, both archive versions, staged metadata and source
notebooks) and another 7,754 text files of the primary task runs. There were
no known local credential, common credential-pattern, or personal-path
matches. No unsafe ZIP member names, archive symlinks or unexpected binary
payloads were detected in release archives. This is a bounded scan, not a
proof of absence of every possible secret. Seeded scenario values are test
fixtures. The public safety notice must retain the instruction not to visit
scenario URLs, contact scenario addresses, or connect tools to production.
MIT LICENSE and upstream NOTICE are included in both Datasets.

The native tasks contain eight completed full-matrix scores across five
models; three incomplete Dual runs retain their errored status. The merged
Neon Dual score is strict but not native. Luna's alternate task is complete
with an identical strict score; GPT-OSS has a separate merged observed-action
score. Neither is attached as a primary native Dual task. The alternate,
continuation, pilot and historical-task resources are excluded from the
public transition. Public comparison is via the aggregate archive; the
historical native collection remains private.

23 focused tests passed. The archive is generated from verified audit checksums
with `export_v4_release_results.py` and is not a native score import.

## Transition

The user explicitly authorized publication of the reviewed V4 release.
Publish only the two reviewed Datasets, the two primary tasks and their
reviewed backing notebooks, and the primary collection. Recheck the public
metadata and public reader access after transition; do not expose diagnostics.

## Public transition status

- Runtime v3 and aggregate results v2: public, verified via server metadata
  and anonymous downloads (HTTP 200, expected sizes 145,556 and 28,467 bytes).
- Primary Solo and Dual v1 tasks and their backing notebooks: published and
  confirmed by the task API. Anonymous task page requests returned HTTP 200.
- Original historical tasks, observed-action Dual and both continuation tasks:
  confirmed private and backing notebooks unpublished.
- Primary collection: [DUMA-Bench: Interactive Agent Security](https://www.kaggle.com/benchmarks/ivanblch/duma-bench),
  public v1. The owner confirmed the irreversible publication and Apache 2.0
  collection license. The published Datasets retain their MIT terms.
- The overall-score setting is `No overall score`, as the former percentage
  of tasks passed ignored numeric scores. Solo and Dual are displayed separately.
- Anonymous HTTP request returned 200 with the expected collection title.
  A fresh private Safari window (sign-in/register links visible) rendered both
  task rows, five models, all eight native values, and the public runtime v3
  and results v2 links. No model calls were required for this verification.
