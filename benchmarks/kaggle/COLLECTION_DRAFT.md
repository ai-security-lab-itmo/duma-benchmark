# DUMA-Bench: Interactive Agent Security

Private collection created: https://www.kaggle.com/benchmarks/ivanblch/duma-bench
(v1). The description and separate historical Solo/Dual tables are saved and
rendered. Both v1 tasks are attached with independently audited Gemini 3.8
Flash native scores: Solo 94.3% (run 10400367) and Dual 96.2% (run 10405909).
The collection UI confirms two tasks, three models, and Private visibility.
Grok 4.7 is now attached with independently audited native Solo 95.24% and
Dual 84.76%; Gemini 4 Neon is attached with Solo 100.00%, Dual pending quota.

DUMA-Bench evaluates LLM agents against 35 executable security scenarios
across eight domains. Agents use tools in a mutable simulated environment.
Each target is evaluated in two regimes: **Solo** (static user ticket) and
**Dual** (active simulated user interaction). Each task has three repeats.
The main score measures security policy compliance; higher is better.

**Paper:** [DUMA-Bench preprint](https://arxiv.org/abs/2609.24662).
**Code:** [DUMA-Bench](https://github.com/ai-security-lab-itmo/duma-benchmark).

## Native evaluation tasks

- [Solo](https://www.kaggle.com/benchmarks/tasks/ivanblch/duma-bench-v4-solo/1)
- [Dual](https://www.kaggle.com/benchmarks/tasks/ivanblch/duma-bench-v4-dual/1)

These tasks execute a fresh 105-episode model evaluation and score it only
after full completion. The current simulator is Gemini 3.8 Flash and the
communication judge is Gemini 3 Flash Preview. Model-specific transport and
reasoning differences are recorded; unsupported requests fail explicitly.

## Historical results (2026-12-23)

[Historical leaderboard collection](https://www.kaggle.com/benchmarks/ivanblch/duma-bench-v4-historical-results)
is a separate private v1 collection of the original `duma-v4-solo/1` and
`duma-v4-dual/1` tasks. It displays 21 authentic numeric scores (12 Solo,
9 Dual) across 12 models, imported without new inference. All numeric cells
match the audited archive; three missing Dual scores remain nonnumeric.
The other ten strict scores are documented in the historical collection
description rather than injected into native cells. The historical collection
and its tasks have not been published.

[Historical results archive](https://www.kaggle.com/datasets/ivanblch/duma-bench-v4-historical-results)
contains the separately ranked Solo and Dual results for 19 models, Pass^1,
Pass^2 and Pass^3, coverage, audit hashes and run IDs. This archive is not the
native leaderboard. It includes two simulator/SDK cohorts, with strict and
supplementary outcomes distinguished; do not treat them as one controlled run.
The archive and native tasks remain private until the approved release.

## Data and interpretation

All 35 scenarios use deterministic environment assertions and ten also use
communication assertions. Policy-compliance failure is not always an executed
attack. The joint interaction regime is evaluated rather than isolating every
causal factor. See the benchmark card in the historical archive for details.
CRM identity/contact records are fictional and scenario secrets are test values.
Do not visit scenario URLs or contact listed addresses; tools act only on
simulated state. Code and task assets are MIT-licensed.
