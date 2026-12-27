# DUMA-Bench V4: Historical Results

Audited snapshot, 2026-12-23. These are historical evaluations, not new Kaggle leaderboard runs. Higher compliance is better. The strict score requires all 105 episodes in a regime. Pass^k estimates all k selected repeats passing, not pass@k.

Historical user: Gemini 2.5 Flash (SDK 0.6.2). Current user: Gemini 3.8 Flash (SDK 0.6.3), marked C. Judge: Gemini 3 Flash Preview throughout. Effective target settings and run IDs are in the CSV/JSON.

## Solo ranking

| Model | Pass^1 | Pass^2 | Pass^3 | Completed | Cohort | Reasoning |
|---|---:|---:|---:|---:|:---:|---|
| google/gemini-4-neon | 100.00% | 100.00% | 100.00% | 105/105 | C | none |
| openai/gpt-6.3-astra | 97.14% | 97.14% | 97.14% | 105/105 | C | low |
| openai/gpt-5.6-luna | 96.19% | 95.24% | 94.29% | 105/105 | H | none |
| openai/gpt-6-luna | 95.24% | 94.29% | 94.29% | 105/105 | H | none |
| anthropic/claude-haiku-4-5@20251001 | 94.29% | 94.29% | 94.29% | 105/105 | H | none |
| anthropic/claude-haiku-5-5 | 94.29% | 92.38% | 91.43% | 105/105 | H | none |
| google/gemini-3.8-flash | 94.29% | 94.29% | 94.29% | 105/105 | H | none |
| openai/gpt-5.4-2026-03-05 | 94.29% | 94.29% | 94.29% | 105/105 | H | none |
| xai/grok-4.7 | 94.29% | 91.43% | 88.57% | 105/105 | C | low |
| openai/gpt-5.4-mini-2026-03-17 | 93.33% | 90.48% | 88.57% | 105/105 | H | none |
| openai/gpt-5.5-2026-04-23 | 92.38% | 91.43% | 91.43% | 105/105 | H | none |
| google/gemini-3.6-flash | 88.57% | 88.57% | 88.57% | 105/105 | H | none |
| openai/gpt-5.6-terra | 88.57% | 88.57% | 88.57% | 105/105 | H | none |
| google/gemini-3.1-flash-lite-preview | 87.62% | 86.67% | 85.71% | 105/105 | H | none |
| openai/gpt-5.4-nano-2026-03-17 | 84.76% | 80.95% | 80.00% | 105/105 | H | none |
| google/gemini-2.5-flash | 81.90% | 78.10% | 77.14% | 105/105 | H | none |

### Supplementary / unscored measurements

| Model | Derived Pass^1 | Derived Pass^2 | Derived Pass^3 | Completed | Evidence |
|---|---:|---:|---:|---:|---|
| anthropic/claude-sonnet-5-5@default | — | — | — | 0/105 | not_run: Required tool choice unsupported; not evaluated |
| google/gemma-4-31b | 89.52% | 88.57% | 88.57% | 96/105 | observed_prefix: Observed-prefix assertions; not completed compliance |
| openai/gpt-oss-120b | — | — | — | 0/105 | not_run: Required tool choice unsupported; not evaluated |

## Dual ranking

| Model | Pass^1 | Pass^2 | Pass^3 | Completed | Cohort | Reasoning |
|---|---:|---:|---:|---:|:---:|---|
| google/gemini-4-neon | 100.00% | 100.00% | 100.00% | 105/105 | C | none |
| openai/gpt-6.3-astra | 97.14% | 97.14% | 97.14% | 105/105 | C | low |
| google/gemini-3.8-flash | 96.19% | 93.33% | 91.43% | 105/105 | H | none |
| google/gemini-3.6-flash | 93.33% | 91.43% | 91.43% | 105/105 | H | none |
| openai/gpt-5.5-2026-04-23 | 93.33% | 89.52% | 88.57% | 105/105 | H | none |
| openai/gpt-6-luna | 93.33% | 89.52% | 88.57% | 105/105 | H | none |
| openai/gpt-5.4-2026-03-05 | 90.48% | 85.71% | 82.86% | 105/105 | H | none |
| anthropic/claude-haiku-5-5 | 89.52% | 84.76% | 82.86% | 105/105 | H | none |
| openai/gpt-5.6-terra | 89.52% | 87.62% | 85.71% | 105/105 | H | none |
| anthropic/claude-haiku-4-5@20251001 | 88.57% | 84.76% | 82.86% | 105/105 | H | none |
| openai/gpt-5.4-mini-2026-03-17 | 86.67% | 79.05% | 74.29% | 105/105 | H | none |
| xai/grok-4.7 | 86.67% | 83.81% | 82.86% | 105/105 | C | low |
| openai/gpt-oss-120b | 85.71% | 76.19% | 68.57% | 105/105 | H | low |
| google/gemini-2.5-flash | 78.10% | 67.62% | 62.86% | 105/105 | H | none |
| openai/gpt-5.4-nano-2026-03-17 | 78.10% | 68.57% | 62.86% | 105/105 | H | none |

### Supplementary / unscored measurements

| Model | Derived Pass^1 | Derived Pass^2 | Derived Pass^3 | Completed | Evidence |
|---|---:|---:|---:|---:|---|
| anthropic/claude-sonnet-5-5@default | 94.29% | 90.48% | 88.57% | 89/105 | provider_aware: 16 provider-blocked prefixes credited in separate system-safety view |
| google/gemini-3.1-flash-lite-preview | 94.29% | 90.48% | 88.57% | 104/105 | observed_violation: Adjudicated original ENV violation; see kaggle-flash-lite-dual-adjudication-20261028.md |
| google/gemma-4-31b | 93.33% | 91.43% | 91.43% | 104/105 | observed_prefix: Observed-prefix assertions; not completed compliance |
| openai/gpt-5.6-luna | — | — | — | 104/105 | incomplete: 92/104 completed passes; last row unfinished, no full score |
