# Phase 0 verification findings (no spend incurred)

Verified 2026-06-15 against official docs plus high-consensus secondary sources. No paid API
was called. Confidence is tagged per item:

- **[DOC]** confirmed against an official provider doc.
- **[CONSENSUS]** multiple independent secondary sources agree; the official page is
  JS-rendered or account-gated, so confirm the exact figure on the first smoke call / console.
- **[SMOKE]** can only be confirmed by a live call; deferred until keys + go-ahead.
- **[USER]** account/tier-specific; the user must read it off their own console/dashboard.

No **[CONSENSUS]** or **[SMOKE]** number is allowed to be load-bearing for spend: the safety
model is hard `--max-spend` / `--max-requests` caps + a printed cost projection before the
first request + the first smoke call confirming the actual billed rate from Cost Explorer.

---

## Bedrock (primary, AWS $100)

### Invocation API — ConverseStream is the uniform path [DOC]
`bedrock-runtime` `converse_stream` (boto3) takes one request shape across model families
(`modelId`, `messages=[{role, content:[{text}]}]`, `inferenceConfig={maxTokens, temperature, topP, stopSequences}`)
and returns an `EventStream` with these events, in order:
`messageStart` -> `contentBlockStart` -> `contentBlockDelta` -> `contentBlockStop` -> `messageStop` -> `metadata`.

- **TTFT token**: the first `contentBlockDelta` event; the text is in `delta.text`. Client-side
  TTFT = timestamp(first `contentBlockDelta`) - send timestamp. This matches how every other
  backend will time TTFT, so the metric is identical across providers.
- **Usage** (in the final `metadata` event, `usage` object): `inputTokens`, `outputTokens`,
  `totalTokens`, and the cache fields `cacheReadInputTokens`, `cacheWriteInputTokens`.
- **Server-side latency**: `metadata.metrics.latencyMs` (recorded as an extra field; not used
  for the cross-provider TTFT metric, which stays client-side).

Decision: use `ConverseStream` for all Bedrock models (Nova, Claude, Llama). It avoids the
per-model body schemas that `InvokeModelWithResponseStream` requires and surfaces TTFT + usage
+ cache tokens uniformly.
Source: <https://docs.aws.amazon.com/boto3/latest/reference/services/bedrock-runtime/client/converse_stream.html>,
<https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ConverseStreamMetadataEvent.html>

Bedrock also added a CloudWatch `TimeToFirstToken` metric for both streaming APIs (Mar 2026),
which can corroborate the client-side TTFT but is not the source of truth here.
Source: <https://aws.amazon.com/about-aws/whats-new/2026/03/amazon-bedrock-observability-ttft-quota/>

### Model IDs — newer models require a regional inference profile [DOC]
Bare on-demand foundation-model IDs return `ValidationException: ... on-demand throughput isn't
supported. Retry ... with the ID or ARN of an inference profile` for newer models. Use the US
cross-region inference profile ID (prefix `us.`) for safety. Per-model IDs live on each model's
detail page ("models at a glance"). Confirmed example from the docs:
`us.anthropic.claude-3-haiku-20240307-v1:0` is a valid US profile (bare
`anthropic.claude-3-haiku-20240307-v1:0` also still works on-demand for this older model).
Planned probe set (exact IDs to confirm on the model cards + first smoke call):
- Nova Micro: `us.amazon.nova-micro-v1:0` (bare `amazon.nova-micro-v1:0`)
- Nova Lite: `us.amazon.nova-lite-v1:0` (bare `amazon.nova-lite-v1:0`)
- Claude 3 Haiku: `us.anthropic.claude-3-haiku-20240307-v1:0` [DOC]
- Llama (a small Llama 3.x, e.g. `us.meta.llama3-1-8b-instruct-v1:0`) — confirm exact ID/availability
Source: <https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-support.html>

### Prompt caching — cache hit is black-box observable [DOC]
Caching is supported on Claude and Nova on Bedrock. Enable with a `cachePoint` block in the
request `content`; a hit shows up as a nonzero `usage.cacheReadInputTokens` in the response
(write shows as `cacheWriteInputTokens`). Cache read bills ~10% of input; cache write ~25%
premium. Minimum cacheable prefix: Nova ~1,024 tokens, Claude Haiku 3.5 ~2,048 tokens (Claude
3 Haiku caching support to confirm on smoke; the cache experiment will run on Nova, which both
supports caching and is the cheapest probe model). Cache reads are not counted against TPM.
Sources: <https://aws.amazon.com/about-aws/whats-new/2025/09/cache-management-anthropics-claude-models-bedrock>,
<https://aws.amazon.com/about-aws/whats-new/2026/01/amazon-bedrock-one-hour-duration-prompt-caching>

### Pricing (on-demand, per 1M tokens) [CONSENSUS]
| Model | input $/1M | output $/1M | ~cost / probe (500 in + 150 out) |
|---|---|---|---|
| Nova Micro | 0.035 | 0.14 | $0.0000385 |
| Nova Lite | 0.06 | 0.24 | $0.000066 |
| Claude 3 Haiku | 0.25 | 1.25 | $0.0003125 |
| Llama 3.3 70B | 0.72 | 0.72 | $0.000468 |
Cache read ~= 0.1x input; cache write ~= 1.25x input. These have been stable; confirm the
exact billed rate from Cost Explorer after the first smoke call.
Source: <https://aws.amazon.com/bedrock/pricing/>

### Data handling / ToS [DOC]
"Your content is not used to improve the base models and is not shared with any model
providers." Encrypted in transit/at rest, stays in-Region. No restriction on measuring your
own usage's latency. Caveat: cross-region inference profiles may store I/O in opt-in
destination Regions for abuse detection, so keep probes synthetic and benign (we do anyway).
Source: <https://aws.amazon.com/bedrock/faqs/>

---

## OpenAI (secondary, ~$10)

- **Model + price**: `gpt-4.1-nano`, $0.10/1M in, $0.40/1M out, cached input $0.025/1M.
  ~$0.00011 per 500-in/150-out probe; $10 ~= 90k probes. [CONSENSUS]
  Source: <https://openai.com/api/pricing/>
- **Backend shape**: must use `/v1/chat/completions` with `messages` (not the `/v1/completions`
  `prompt` shape the current loadgen uses). [DOC]
- **Streaming TTFT**: streamed `chat.completion.chunk`s carry `choices[0].delta.content`; first
  such chunk = TTFT. [DOC]
- **Usage in stream**: set `stream_options={"include_usage": true}` to get a final chunk with
  `usage`; the current loadgen already sets `stream_options.include_usage`. [DOC]
- **Cache observable**: `usage.prompt_tokens_details.cached_tokens` reports the cache-hit token
  count (present even for <1024-token prompts, where it reads 0). [DOC]
  Sources: <https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create>,
  <https://developers.openai.com/api/docs/guides/prompt-caching>
- **Rate limits**: tier/account-specific (Tier-1 is ~hundreds RPM / ~100k-200k TPM for the
  4o-class; nano-specific not published). [USER] Confirm from platform.openai.com -> Limits;
  design a cadence well under it and treat 429 as an admission signal.
- **ToS**: measuring your own latency is fine. The Services Agreement bars using the service to
  build a competing model and bars circumventing rate limits — so the self-burst must stay
  within the account's allowed limits and capture 429s, never evade them.
  Source: <https://openai.com/policies/services-agreement/>

---

## Gemini (light, free tier)

- **Exact model ID + limits are account/tier-specific** and the official rate-limits page now
  defers to the AI Studio dashboard rather than publishing fixed numbers. [DOC that it defers]
  Source: <https://ai.google.dev/gemini-api/docs/rate-limits>
- **Consensus free-tier baseline** (confirm in AI Studio): Gemini 2.5 Flash ~10 RPM / 250 RPD;
  2.5 Flash-Lite ~15 RPM / 1,000 RPD; shared ~250k TPM; preview 3.x Flash models more
  restrictive. [CONSENSUS] The user said "3.1 Flash" — most likely `gemini-2.5-flash` or a
  preview `gemini-3.1-flash-lite`; **the exact model the key reaches must be confirmed** (Phase
  0 item the brief flags explicitly).
- **Data use**: free-tier inputs/outputs are used to improve Google products -> all probe
  prompts MUST be synthetic with zero sensitive content. [DOC]
- **Streaming TTFT**: `streamGenerateContent` (SSE) yields incremental chunks; first chunk =
  TTFT. [DOC]
- **429 under burst**: low RPM/RPD means a burst trips 429 quickly; capture that as the
  admission-control / isolation signal rather than queueing latency (a valid but different
  signal, per the research direction). [DOC behavior]

---

## Cross-cutting

- **All three streaming paths surface a first-token event** (vLLM SSE `choices[0].text`,
  Bedrock `contentBlockDelta.delta.text`, OpenAI `choices[0].delta.content`, Gemini SSE chunk).
  TTFT semantics will be identical (client-side first-content-delta minus send). Each must be
  validated against a hand-timed call on the first smoke. [SMOKE]
- **Output-length control differs**: the local engine forces exact output via `ignore_eos=true`;
  the APIs have no equivalent, so `target_output_tokens` becomes a `maxTokens` cap and the model
  stops at EOS. Actual output is read from provider `usage` (the metrics layer already prefers
  `usage_output_tokens`). The `output_token_mismatch_frac` validator must therefore be treated
  as informational (not invalid) for API backends.
- **Per-experiment cost model fits every budget with large margin** (verified prices + caps):
  - Time-of-day probe, 48h @ 1 req/90s (~1,920 reqs): Nova Micro ~$0.07; Claude 3 Haiku ~$0.60;
    GPT-4.1 nano ~$0.21; Gemini $0.
  - Self-burst run (~2,000 reqs @ 768/320): Nova Micro ~$0.14; Claude 3 Haiku ~$1.18.
  - Cache test (~500 repeated-prefix reqs): pennies on Nova.
  - A full 2-week Bedrock deep probe on Nova stays well under $10 of the $100 credit; Claude
    Haiku is reserved for short experiments. OpenAI hard-capped well under $10; Gemini $0.

## Live verification — Bedrock smoke (2026-06-15, $0.00000053 spent)
One guarded `converse_stream` call via `scripts/smoke_bedrock.py` (profile `tenantbench`,
us-east-1, Free Plan account). Confirmed:
- **Nova Micro on-demand uses the BASE id `amazon.nova-micro-v1:0`** — no inference profile
  required. Control-plane `get_foundation_model` reports `inferenceTypesSupported` includes
  `ON_DEMAND`, and the live call succeeded with the base id. (Newer models e.g. Claude Sonnet 4
  still need `us.` profiles; Claude 3 Haiku to confirm the same way when used.)
- **ConverseStream shape verified live**: text in `contentBlockDelta.delta.text`; final
  `metadata.usage` had `inputTokens=7`, `outputTokens=2`; `cacheReadInputTokens`/
  `cacheWriteInputTokens` absent when no cache point is sent; `metadata.metrics.latencyMs=202`.
- **TTFT validated** against a hand-timed `perf_counter` clock: client TTFT 549 ms vs server
  `latencyMs` 202 ms on a cold first call. The gap is the Windows->us-east-1 network path; keep
  one host per measurement window. Capture server `latencyMs` to decompose server vs network.
- IAM (`bedrock:GetFoundationModel`, `bedrock:InvokeModelWithResponseStream`/Converse) and the
  named-profile credential path both work.

## Open items
1. ~~AWS account setup~~ DONE and verified (us-east-1, profile `tenantbench`, Free Plan, credit
   to 2027-06-10). Nova Micro base-id on-demand confirmed by live smoke.
2. OpenAI Tier and `gpt-4.1-nano` rate limits — confirm from the dashboard (keys in env, ready).
3. The exact Gemini model ID the key reaches and its free-tier RPM/RPD (from AI Studio).
4. Claude 3 Haiku on Bedrock: confirm base-id vs `us.` profile on first use (same method).
