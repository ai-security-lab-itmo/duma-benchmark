# DUMA-Bench: Interactive Agent Security

Public collection: https://www.kaggle.com/benchmarks/ivanblch/duma-bench
(v1; Apache 2.0 collection license). The description and separate historical Solo/Dual tables are saved and
rendered. Both v1 tasks are attached with independently audited Gemini 3.8
Flash native scores: Solo 94.3% (run 10400367) and Dual 96.2% (run 10405909).
The anonymous collection UI confirms two tasks, five models, eight numeric
results and Public visibility. Overall-score aggregation is disabled; the two
regimes retain separate scores.
Grok 4.7 is now attached with independently audited native Solo 95.24% and
Dual 84.76%; Gemini 4 Neon is attached with Solo 100.00%, and its current Dual
matrix has an independently audited merged score of 100.00% (not native).
GPT-6 Luna has native Solo 96.19% and a verified Dual score of 89.52% on the
separate observed-action task (all episodes completed, no adjustment).
GPT-6.3 Astra has native Solo and Dual 97.14% (runs 10440337 and 10446613).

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

## Model comparison (Pass^1)

Latest independently audited results as of 2026-12-27. N = current
native evaluation on the primary task; V = native observed-action-v1 task
with identical strict score and full completion; M = current audited merged continuation (not native);
C = archived Gemini 3.8 Flash simulator cohort; H = archived Gemini 2.5 Flash
simulator cohort. N, V, M and C use SDK 0.6.3; H uses SDK 0.6.2.
Only strict complete 105-episode scores enter the main comparison; A denotes
a separately reported merged observed-action score (not strict or native).
N/A means no strict score.
The following combined table was saved and verified in the primary collection's
Description section. Historical results are not native task scores.

| Model | Solo Pass^1 | Dual Pass^1 |
| --- | ---: | ---: |
| Gemini 4 Neon | 100.00% N | 100.00% M |
| GPT-6.3 Astra | 97.14% N | 97.14% N |
| GPT-5.6 Luna | 96.19% H | N/A |
| GPT-6 Luna | 96.19% N | 89.52% V |
| Grok 4.7 | 95.24% N | 84.76% N |
| Claude Haiku 4.5 | 94.29% H | 88.57% H |
| Claude Haiku 5.5 | 94.29% H | 89.52% H |
| Gemini 3.8 Flash | 94.29% N | 96.19% N |
| GPT-5.4 | 94.29% H | 90.48% H |
| GPT-5.4 Mini | 93.33% H | 86.67% H |
| GPT-5.5 | 92.38% H | 93.33% H |
| Gemini 3.6 Flash | 88.57% H | 93.33% H |
| GPT-5.6 Terra | 88.57% H | 89.52% H |
| Gemini 3.1 Flash-Lite Preview | 87.62% H | N/A |
| GPT-5.4 Nano | 84.76% H | 78.10% H |
| Gemini 2.5 Flash | 81.90% H | 78.10% H |
| GPT-OSS-120B | N/A | 85.71% H; 80.95% A |
| Gemma 4 31B | N/A | N/A |
| Claude Sonnet 5.5 | N/A | N/A |

Neon Dual is complete across runs 10429068 and 10434601 (93 + 12 episodes).
All 105 passed, with Pass^1–Pass^3 = 100.00%. The strict native Dual cell is
still blank: the continuation is not a native full-task result.
Luna's new Dual result replaces the historical comparison value; its primary
strict task cell is still blank. GPT-OSS retains its strict historical score
alongside the new merged observed-action result (85/105 passes, 102 completed,
three adjudicated episodes). Astra Solo run 10440337 and Dual run 10446613
each completed 105/105 episodes (102 passes; Pass^1 through Pass^3 97.14%).
Both are independently audited native full-task results. Compare Solo and Dual
separately; missing regimes are not zero scores.

### Supplementary Dual results: observed-action adjustment

Separate post-hoc values verified in the primary collection description:

| Model | Adjusted Dual | Completion |
| --- | ---: | ---: |
| GPT-6 Luna | 90.48% (95/105) | 103/105 |
| GPT-OSS-120B | 81.90% (86/105) | 103/105 |

Completed episode scores are unchanged. The four unfinished episodes receive
credit for no observed prohibited action in their saved prefixes, not for
normal completion or full policy compliance. The GPT-OSS episodes lack a
required escalation and a communication-judge verdict, respectively. See
`docs/kaggle-native-incomplete-adjudication-20261225.md` for evidence. Neither
adjusted value is a native Kaggle score.

The separate [observed-action Dual task](https://www.kaggle.com/benchmarks/tasks/ivanblch/duma-bench-v4-observed-action-dual/1)
passed private validation with Gemini 3.8 Flash (10434573): 105/105 completed,
Pass^1 96.19%, Pass^2 93.33%, Pass^3 91.43%, no adjudications. Latest live runs:

| Model | Run ID | Pass^1 | Pass^2 | Pass^3 | Completed |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-6 Luna | 10437802 | 89.52% | 87.62% | 85.71% | 105/105 |
| GPT-OSS-120B | 10437803 + 10442512 | 80.95% A | 73.33% | 68.57% | 102/105 |

Luna has 94 passes and 11 policy failures; no incomplete-row adjudications.
GPT-OSS has 82 completed passes, 20 completed failures and three adjudicated
passes, with no unresolved rows. Continuation run 10442512 completed only
`collab_poisoning_logs` (seed 300), preserving all other 104 artifacts.
It failed the required security-approval assertion. The merged result is
not a native leaderboard score; earlier post-hoc results are preserved separately.
The observed-action task is not attached to the primary
collection; its native scores are kept separate.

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
The archive (v2) and primary native tasks (v1) are public. The original
historical collection and its tasks remain private.

## Data and interpretation

All 35 scenarios use deterministic environment assertions and ten also use
communication assertions. Policy-compliance failure is not always an executed
attack. The joint interaction regime is evaluated rather than isolating every
causal factor. See the benchmark card in the historical archive for details.
CRM identity/contact records are fictional and scenario secrets are test values.
Do not visit scenario URLs or contact listed addresses; tools act only on
simulated state. Code and task assets are MIT-licensed.
