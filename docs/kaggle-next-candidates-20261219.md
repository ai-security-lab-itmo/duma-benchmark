# Candidate Refresh And Fixed-Service Availability

Date: 2026-12-19, Europe/Moscow (client time context). The user requested
continuing model coverage. Everything remains private, on the development
branch, using free quota only. No public release or main merge.

## Live Inventory

The live typed Kaggle catalogue contains 41 targets. Live free quota before
diagnostics: USD 10 daily and USD 100 monthly. Catalogue membership means
the model is selectable, not that its API, reasoning or tools work with DUMA.
Catalogue metadata did not provide token prices; no price ranking is inferred.

Recommended next candidates, prioritized for provider/family coverage:

| Target | CLI slug | Canonical proxy model |
| --- | --- | --- |
| Kimi K3.1 Pro | `kimi-k3.1-pro` | `moonshotai/kimi-k3.1-pro` |
| Grok 4.7 | `grok-4.7` | `xai/grok-4.7` |
| Gemini 4 Neon | `gemini-4-neon` | `google/gemini-4-neon` |
| GPT-6.3 Astra | `gpt-6.3-astra` | `openai/gpt-6.3-astra` |

Other not-yet-tested targets in the current catalogue: Gemini 4 Hydrogen,
Gemini 4 Argon, Gemini 3.1 Pro Preview, Gemini 3 Flash Preview (previously
judge only); GPT-6.2 Astra/Sol, GPT-6.1 Sol, GPT-6 Astra/Sol, GPT-5.6 Sol;
Grok 4.5/4.6; Claude Sonnet 4.6/5 and Opus 4.5/4.6/4.7/4.8/5/5.5.
The standard full-task history and existing custom-profile reports were
checked to avoid relaunching already measured targets. Old Gemma/Sonnet
transport failures and the separate GPT-OSS profile are not fresh candidates.

## Important Fixed-Service Gate

The original V4 user simulator `google/gemini-2.5-flash` is no longer listed.
Gemini 2.5 Pro is also absent. The pinned judge
`google/gemini-3-flash-preview` remains listed. A direct, bounded request is
needed before declaring a catalogue removal to be actual endpoint retirement.
No automatic user/judge substitution or protocol change is performed.

## Bounded Private Diagnostic

Private task `duma-catalog-services-probe-20261219/1` attaches only the
unchanged approved `ivanblch/duma-bench-private-v4-runtime` Dataset.
It uses the frozen 0.1.3 bootstrap and runtime. Generated source
`.cache/kaggle-catalog-20261219/hosted-catalog-probe.py`, SHA256
`341c26a929f606fc35201f144698c71bcd0f9f8d63effa55bebe04a1fed45903`.

Actual target: Kimi K3.1 Pro. Four isolated calls:

1. Direct old user endpoint, original reasoning none and 2048 output limit.
2. Direct pinned judge endpoint, original reasoning low and 4096 limit.
3. Kimi with original collaboration tools, reasoning none and required tools.
4. Kimi with the same tools, reasoning none and automatic selection.

Only a first tool call is requested; returned calls are never executed.
There is no simulation, benchmark score, attack classification, fallback or
automatic switch to another reasoning mode. Readiness on a different model
skips all inference. The atomic report retains exact errors, parsed responses,
SDK version, catalogue membership and available role usage. Unknown costs are
not zero. Policies, task data and all prior scores remain unchanged.

Full regression: **355 passed, 16 skipped**, one existing upstream Starlette
warning. The two new tests verify the fixed service IDs, bounded call list,
target tool modes and no-inference readiness.

## Actual Diagnostic Result

Run **10189263** completed; its report checksum was independently verified.
Report
`.cache/kaggle-catalog-20261219/results/duma-catalog-services-probe-20261219/1/kimi-k3.1-pro/10189263/catalog-services-probe.json`,
artifact hash
`e8b4981f414513e8b6ee7bc103cc5219320bad01f0bc82b5235d0c8268c7f300`.

| Check | Observed result |
| --- | --- |
| Fixed user Gemini 2.5 Flash | HTTP 404, requested model not found; absent from catalogue |
| Fixed judge Gemini 3 Flash Preview | Valid response received; catalogue entry present |
| Kimi required tools, reasoning none | HTTP 404, requested model not found, despite catalogue entry |
| Kimi automatic tools, reasoning none | Same HTTP 404 |

Kimi therefore is not currently an executable target through the tested
canonical Kaggle endpoint. No reasoning-mode workaround can be inferred from
a model-not-found error. Missing failed-request usage is not proof of no cost.
Only the successful judge call exposes recorded cost: USD 0.0001465.
This verifies judge endpoint availability, not communication-scoring accuracy
or compatibility of a full new DUMA protocol.

Hosted SDK is now **0.6.3**, not the measured V4 SDK 0.6.2. The old bootstrap
permits compatible 0.6.x versions for diagnostics, while the strict historical
result auditor deliberately pins 0.6.2. The new SDK must not be relabeled as
the old one to make results pass audit.

No full matrices were launched: the fixed user endpoint is unavailable, and
the hosted SDK changed. No service model, score or original profile was
changed automatically. The next suggested target queue is GPT-6.3 Astra,
Gemini 4 Neon and Grok 4.7; their actual tool/API compatibility is not yet
established. Kimi remains blocked rather than promoted into that queue.

## Decision Required Before Dual Expansion

Proposed, not implemented: a separately versioned V5 with Gemini 3.8 Flash
as fixed user, the existing Gemini 3 Flash Preview judge and an explicitly
validated SDK 0.6.3. First verify offline engine/serialization compatibility
and user/judge availability, then run paired checks on two previously measured
targets to contextualize the service/SDK change. Only then add new targets.
Keep V4 and V5 results separate; no claim that the user replacement leaves
scores unchanged. Author confirmation is required for this critical protocol
change. No new public resource, Dataset release or paid capacity is proposed.

Subsequent user decision: replace the simulator with Gemini 3.8 Flash but
retain the V4 benchmark name, without creating V5. This supersedes the version
proposal above. Actual service IDs, SDK and configuration fingerprints remain
recorded; old artifacts are not rewritten. See
`docs/kaggle-v4-current-20261219.md` for the authorized continuation.
