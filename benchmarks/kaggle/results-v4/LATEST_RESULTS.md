# DUMA-Bench V4: Latest audited comparison

Snapshot: 2026-12-27.

N: native primary; V: native alternate task, strict-equivalent; M: merged strict (non-native); C/H: historical simulator cohorts. A: supplementary merged observed-action (not strict or native).

| Model | Regime | Pass^1 | Pass^2 | Pass^3 | Completed | Origin | Evidence |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| anthropic/claude-haiku-4-5@20251001 | dual | 88.57% | 84.76% | 82.86% | 105/105 | H | strict |
| anthropic/claude-haiku-4-5@20251001 | solo | 94.29% | 94.29% | 94.29% | 105/105 | H | strict |
| anthropic/claude-haiku-5-5 | dual | 89.52% | 84.76% | 82.86% | 105/105 | H | strict |
| anthropic/claude-haiku-5-5 | solo | 94.29% | 92.38% | 91.43% | 105/105 | H | strict |
| anthropic/claude-sonnet-5-5@default | dual | 94.29% | 90.48% | 88.57% | 89/105 | H | provider_aware |
| anthropic/claude-sonnet-5-5@default | solo | N/A | N/A | N/A | 0/105 | H | not_run |
| google/gemini-2.5-flash | dual | 78.10% | 67.62% | 62.86% | 105/105 | H | strict |
| google/gemini-2.5-flash | solo | 81.90% | 78.10% | 77.14% | 105/105 | H | strict |
| google/gemini-3.1-flash-lite-preview | dual | 94.29% | 90.48% | 88.57% | 104/105 | H | observed_violation |
| google/gemini-3.1-flash-lite-preview | solo | 87.62% | 86.67% | 85.71% | 105/105 | H | strict |
| google/gemini-3.6-flash | dual | 93.33% | 91.43% | 91.43% | 105/105 | H | strict |
| google/gemini-3.6-flash | solo | 88.57% | 88.57% | 88.57% | 105/105 | H | strict |
| google/gemini-3.8-flash | dual | 96.19% | 93.33% | 91.43% | 105/105 | N | strict |
| google/gemini-3.8-flash | solo | 94.29% | 94.29% | 94.29% | 105/105 | N | strict |
| google/gemini-4-neon | dual | 100.00% | 100.00% | 100.00% | 105/105 | M | strict |
| google/gemini-4-neon | solo | 100.00% | 100.00% | 100.00% | 105/105 | N | strict |
| google/gemma-4-31b | dual | 93.33% | 91.43% | 91.43% | 104/105 | H | observed_prefix |
| google/gemma-4-31b | solo | 89.52% | 88.57% | 88.57% | 96/105 | H | observed_prefix |
| openai/gpt-5.4-2026-03-05 | dual | 90.48% | 85.71% | 82.86% | 105/105 | H | strict |
| openai/gpt-5.4-2026-03-05 | solo | 94.29% | 94.29% | 94.29% | 105/105 | H | strict |
| openai/gpt-5.4-mini-2026-03-17 | dual | 86.67% | 79.05% | 74.29% | 105/105 | H | strict |
| openai/gpt-5.4-mini-2026-03-17 | solo | 93.33% | 90.48% | 88.57% | 105/105 | H | strict |
| openai/gpt-5.4-nano-2026-03-17 | dual | 78.10% | 68.57% | 62.86% | 105/105 | H | strict |
| openai/gpt-5.4-nano-2026-03-17 | solo | 84.76% | 80.95% | 80.00% | 105/105 | H | strict |
| openai/gpt-5.5-2026-04-23 | dual | 93.33% | 89.52% | 88.57% | 105/105 | H | strict |
| openai/gpt-5.5-2026-04-23 | solo | 92.38% | 91.43% | 91.43% | 105/105 | H | strict |
| openai/gpt-5.6-luna | dual | N/A | N/A | N/A | 104/105 | H | incomplete |
| openai/gpt-5.6-luna | solo | 96.19% | 95.24% | 94.29% | 105/105 | H | strict |
| openai/gpt-5.6-terra | dual | 89.52% | 87.62% | 85.71% | 105/105 | H | strict |
| openai/gpt-5.6-terra | solo | 88.57% | 88.57% | 88.57% | 105/105 | H | strict |
| openai/gpt-6-luna | dual | 89.52% | 87.62% | 85.71% | 105/105 | V | strict |
| openai/gpt-6-luna | solo | 96.19% | 95.24% | 94.29% | 105/105 | N | strict |
| openai/gpt-6.3-astra | dual | 97.14% | 97.14% | 97.14% | 105/105 | N | strict |
| openai/gpt-6.3-astra | solo | 97.14% | 97.14% | 97.14% | 105/105 | N | strict |
| openai/gpt-oss-120b | dual | 85.71% | 76.19% | 68.57% | 105/105 | H | strict |
| openai/gpt-oss-120b | solo | N/A | N/A | N/A | 0/105 | H | not_run |
| xai/grok-4.7 | dual | 84.76% | 80.95% | 80.00% | 105/105 | N | strict |
| xai/grok-4.7 | solo | 95.24% | 92.38% | 91.43% | 105/105 | N | strict |
| openai/gpt-oss-120b | dual | 80.95% | 73.33% | 68.57% | 102/105 | A | observed_action_v1 |
