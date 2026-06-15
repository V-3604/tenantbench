# tenantbench research direction (proposed 2026-06-13)

Status: PROPOSED, not yet committed. This pivots the framing of tenantbench from a
local-only scheduler benchmark to a multi-tenant isolation audit that spans the engine
and the production API. The existing harness, metrics, and local vLLM results are kept
and repurposed, not discarded.

## Why pivot

The current artifact (FCFS vs priority on local vLLM, two scenarios) is a clean
demonstration but not a citeable novel result. The findings are known and the lane is
crowded by well-funded teams:

- New fair schedulers: VTC (OSDI'24), FairServe (Microsoft, arXiv:2411.15997), Equinox
  (arXiv:2508.16646), PROSERVE (arXiv:2512.12928), FairBatching, Locality-aware Fair
  Scheduling (arXiv:2501.14312). All evaluated on local testbeds.
- Black-box PRIVACY audits of real APIs: Auditing Prompt Caching (arXiv:2502.07776)
  detected cross-user cache sharing in 7 providers including OpenAI.
- Black-box PERFORMANCE audits of real APIs: Etalon (arXiv:2407.07000), LLMPerf,
  GateScope / API-gateway transparency (arXiv:2604.21083, billing accuracy + latency
  consistency).

A solo researcher on a consumer GPU cannot out-engineer the scheduler teams. The
defensible contribution for an individual in a hot systems field is to be the FIRST to
rigorously MEASURE something in the wild that everyone suspects and nobody has quantified.

## The validated gap

Privacy audit of production APIs: done. Performance audit: done. New schedulers: done.
**Multi-tenant ISOLATION / noisy-neighbor audit of a production LLM API: open.**

Nobody has answered the paying customer's actual question:

> As a tenant on a shared LLM endpoint, can I detect and quantify that OTHER tenants are
> degrading my latency and SLO, and how well does the provider isolate me?

Two facts make this both real and tractable:

1. The target admits the phenomenon. A 2026 Bedrock review states Amazon Bedrock "is a
   multi-tenant service subject to noisy-neighbor effects," citing a prompt that takes 2s
   at 8 AM and 6s at 2 PM during peak US hours. This is stated anecdotally in blog posts
   and measured rigorously nowhere.
2. The methodology genre is established and citeable. "Causal Inference for Quantifying
   Noisy Neighbor Effects in Multi-Tenant Cloud Environments" (arXiv:2604.03145, 2026)
   does controlled-experiment + causal-inference noisy-neighbor quantification, but for
   generic CPU/mem/disk/network on Kubernetes, NOT LLM serving. Foundational anchor:
   Pisces (OSDI'12), performance isolation and fairness for multi-tenant cloud storage.

The LLM-serving instance of this measurement is the open seam.

## Working title

"Is your LLM provider a good landlord? Auditing multi-tenant isolation in LLM serving,
from the engine to the API." Final title TBD.

## Design: two halves

### Half 1 — controlled ground truth (home GPU, $0)

On local vLLM you control both tenants and the scheduler, so you can induce a noisy
neighbor on purpose and record its exact fingerprint: how the victim's TTFT, tail, and
SLO move when a heavy neighbor arrives, and how that signature differs across FCFS,
priority, and prefix-cache-sharing engines. This is the existing noisy_neighbor and
token_contention work, reframed as the REFERENCE SIGNATURE rather than the headline.

Output: a labelled library of interference fingerprints (what noisy-neighbor contention
looks like in a system whose scheduler is known).

### Half 2 — audit in the wild (production APIs: Bedrock primary, OpenAI + Gemini secondary)

Three real multi-tenant services are now in budget: Amazon Bedrock (AWS $100 credit,
primary high-volume target), OpenAI ($10, secondary medium-volume), and Gemini free tier
(light, low-cadence third point). You cannot control your neighbors on any of them, so you
probe your own latency continuously and ask whether the controlled fingerprint from Half 1
appears in the black box. Cross-provider comparison is an ISOLATION-STABILITY comparison
(how much each provider's own latency distribution shifts under load and self-induced
contention), NOT a raw-speed comparison: each provider runs a different model on different
hardware with different routing, so "provider A is faster than B" is meaningless and is not
a claim this study makes. The Bedrock protocol below is the template; OpenAI and Gemini run
reduced-cadence versions of the same probes within their budgets and rate limits.

- Time-of-day / load correlation: does p50/p95/p99 TTFT and SLO attainment track US peak
  hours? (The 2s -> 6s anecdote, quantified.)
- Self-induced burst response: fire a heavy concurrent burst from your own account and
  measure whether your own thin probe stream degrades, and how fast it recovers. This is
  the one neighbor you CAN control, and it tests intra-account isolation directly.
- Cache-timing signature: send a repeated prefix and detect the cache-hit TTFT drop
  (Bedrock prompt caching is GA, cache reads bill at ~10% of input). Tests the
  "cache-rich get richer" fairness mechanism on a real service.
- Region as a variable: probe two regions; load and isolation differ by region.

Output: a quantified isolation profile of Bedrock on-demand, with attribution back to the
Half-1 fingerprints, plus the open tool so anyone can run the same audit on their own
provider.

## The hard scientific core (this is what makes it a paper)

Attribution. When latency on a real API jumps, the cause could be a noisy neighbor,
autoscaling, a model-version swap, routing, your own client-side rate limit, or network
jitter. Separating these is the contribution, not a side issue. Half 1 supplies the
known-cause fingerprint; Half 2 looks for that specific signature and uses change-point
detection and load/time-of-day regression to rule out the alternatives. Borrow the
causal-inference framing from arXiv:2604.03145. If this were easy it would be done.

## Metrics

The existing metrics layer transfers unchanged (src/tenantbench/metrics.py): TTFT, TPOT,
goodput, SLO attainment, VTC-style service, jain_service, starvation, and the schedule-lag
loadgen-health invariant (still valid, it is client-side). New analysis code needed:
time-of-day regression, burst change-point detection, and a cache-hit detector on the TTFT
distribution. Candidate new metric: an isolation score (victim degradation per unit of
neighbor load) that is comparable across the local engine and the API.

## Scope and budget — three providers, each within its own free/credit envelope

All token prices and rate limits below are approximate, gathered from secondary sources in
June 2026, and MUST be reconfirmed against official pricing/limits pages before any paid run
(see the build brief Phase 0). They are order-of-magnitude planning numbers, not contract.

The expensive isolated-tier baseline (Bedrock Provisioned Throughput: hourly model units,
often commitment-gated) is OUT of budget and OUT of scope. The home vLLM is a dedicated
single-tenant engine and serves as the free isolation reference instead. No EC2 GPU rented;
Half 1 runs entirely on the home RTX 5070 Ti.

Provider roles and indicative budgets:

- Bedrock (AWS $100, primary). On-demand, multi-tenant. Approx prices: Nova Micro ~$0.035/1M
  in, ~$0.14/1M out; Claude 3 Haiku ~$0.25/1M in, ~$1.25/1M out. A ~500-in/150-out probe is
  ~$0.00004 (Nova Micro) to ~$0.0003 (Claude 3 Haiku). Carries the high-volume continuous
  probing on cheap Nova/Llama models (~$5 per model per 2-week window); Claude Haiku reserved
  for short experiments. Est. total $30-60, under $100. Has prompt caching for the cache test.
- OpenAI ($10, secondary). Cheapest is GPT-4.1 nano (~$0.10/1M in, ~$0.40/1M out); a
  ~500-in/150-out probe is ~$0.00011, so $10 buys ~90k probes. Medium-cadence window plus
  cache-detection (OpenAI caches prefixes automatically and reports cached_tokens). Keep a
  hard spend cap well under $10.
- Gemini (free tier, light). ~10-15 RPM and ~250-1,000 requests/day depending on model;
  shared 250k TPM. Free-tier prompts are used by Google for training, so probes must be
  synthetic with zero sensitive content. Cannot sustain high-rate probing: use a low-cadence
  probe (e.g. one every ~90s stays under 1,000/day) plus rate-limit/429 behavior as its own
  isolation signal. The exact model the key reaches (user reports "3.1 Flash") and its limits
  must be confirmed in Phase 0.

Guardrails: an AWS Budgets alert at $50 and $90; a per-run --max-spend / --max-requests cap;
every paid run prints its projected cost before sending the first request.

## What to build

1. A Bedrock backend for the loadgen: a boto3 InvokeModelWithResponseStream client that
   records TTFT/TPOT into the same record schema the local HTTP backend uses. Metrics layer
   is untouched.
2. A probe/audit mode: long-running low-rate probe with timestamped records over 24-48h
   windows, plus a self-burst injector.
3. Analysis: time-of-day regression, burst change-point detection, cache-hit detector,
   isolation score. This is the new scientific code.

## Accounts and keys

- AWS account with the $100 credit (have it). Enable Bedrock model access for Nova
  Micro/Lite, Claude 3 Haiku, and a Llama model (free to enable, pay per token). IAM
  principal with bedrock:InvokeModel and bedrock:InvokeModelWithResponseStream; an access
  key for boto3. Pick a region (us-east-1 has the most models). AWS Budgets alert at $50/$90.
  The USER does the AWS setup; the build session generates step-by-step instructions and
  waits for confirmation before any Bedrock spend.
- OpenAI API key with ~$10 (have it). Used via env var, never hardcoded.
- Gemini API key, free tier, access to a Flash-class model (have it). Env var.
- Home GPU + existing vLLM setup for Half 1 ($0).
- OPTIONAL: a second account on any provider as "tenant B" for a cross-account
  cache-sharing test (the spicier, privacy-adjacent claim). Within-account cache detection
  is enough to demonstrate the mechanism without it; keep this out of the initial build.

## Nearest neighbors to position against (read before building)

1. Auditing Prompt Caching (arXiv:2502.07776) — the privacy-audit template to mirror;
   our angle is isolation/latency, not privacy/cache-detection.
2. GateScope, API-gateway transparency (arXiv:2604.21083) — closest neighbor; differentiate
   isolation/noisy-neighbor from their billing/consistency focus.
3. Etalon (arXiv:2407.07000) — perf-audit baseline; differentiate single-tenant performance
   characterization from multi-tenant isolation.
4. Causal Inference for Noisy Neighbor (arXiv:2604.03145) — methodology backbone.
5. Pisces (OSDI'12) — foundational isolation/fairness anchor.

## Honest risks and limits

- Attribution is genuinely hard; a weak methodology section sinks the paper.
- The three providers are asymmetric (Bedrock deep, OpenAI medium, Gemini light), so the
  cross-provider claim must be carefully scoped to isolation stability, not coverage parity.
  Gemini's free-tier rate limits mean its "burst" experiment mostly measures 429/admission
  behavior rather than queueing latency; that is a valid but different isolation signal.
- Use only your own accounts/keys. Probe your own latency and your own self-induced burst.
  Do not attempt to read another tenant's data. Follow the responsible-disclosure precedent
  set by the prompt-caching audit work. Check each provider's ToS on benchmarking/probing in
  Phase 0; Gemini free-tier prompts are used for training, so keep all probes synthetic.
