# Design notes

Why each methodological choice was made, and what was rejected. Numbers in brackets are the primary references.

## Open-loop load generation

Closed-loop generators (issue the next request when the previous completes, or hold concurrency constant) couple offered load to server state. When the server slows down, the generator slows down, the queue never builds, and tail latency looks fine. This is the coordinated-omission failure mode known from `wrk2` and HdrHistogram discussions, and it is fatal for an SLO benchmark because SLO violations live exactly in the regime closed-loop generators cannot create. tenantbench precomputes arrival timestamps and issues at those times regardless of completions.

Rejected: constant-concurrency mode as the primary interface. It answers "what can the engine do" (capacity), not "what happens to tenants under this demand" (goodput and fairness). The capacity probe uses open-loop sweeps for consistency.

## Multi-process workers with a measured validity invariant

A single Python event loop saturates well below the request rates a 7-8B model on one GPU can absorb, and the failure is silent: TTFT measurements start including client-side queueing. arXiv:2605.24217 models this as an M/G/1 client queue and shows widely used single-process asyncio benchmark clients inflate TTFT and TPOT at production request rates.

Two consequences in the design:

1. The schedule is precomputed in the parent and sharded round-robin across worker processes, each with its own event loop and connection pool. The realized arrival process is identical regardless of worker count.
2. Schedule lag (actual send time minus intended send time) is recorded per request. If p99 lag exceeds 50 ms the run is marked invalid in `summary.json` and the CLI says to raise `--workers`. The loadgen-bias failure mode is converted from a silent bias into a loud, checkable invariant.

Rejected: trusting any fixed worker count. Hardware varies; the invariant, not the configuration, carries the guarantee.

## Capacity-relative load (rho)

An offered load of 5 rps is meaningless across engines, models, and GPUs. Queueing behavior is governed by utilization, the ratio of offered load to service capacity. Each engine config first gets a capacity probe (geometric rate sweep, stability checked by completion fraction, p99-TTFT growth between window halves, and loadgen validity). Scenarios then specify `rho` so a noisy-neighbor run on vLLM and on SGLang both operate at the same fraction of what that engine can sustain. This is what makes cross-engine fairness comparisons defensible.

Rejected: absolute rates (incomparable across configs) and vendor-published throughput numbers (not measured under this workload).

## SLO-attainment goodput as the headline metric

Throughput counts tokens; tenants buy latency promises. A request that completes 40 seconds late is throughput but not service. Goodput (requests per second meeting TTFT and TPOT SLOs jointly) follows the definition used in the disaggregation and SLO-serving literature (DistServe, and the goodput flags in genai-perf and AIBrix) and extends it per tenant. Both bounds must hold: TTFT alone rewards engines that admit eagerly and then drip tokens; TPOT alone rewards engines that queue forever and then stream fast.

## Token-weighted service and the Jain index for fairness

Fairness needs a service function. Counting requests overweights small requests; counting only output tokens ignores prefill cost. The service function `w_in * prompt_tokens + w_out * output_tokens` with default weights (1, 2) follows the Virtual Token Counter convention from the OSDI '24 fairness paper, which argued decode tokens cost roughly twice prefill tokens per token at serving time. The weights are configurable and logged.

Jain's index over per-tenant service rates is bounded (1/n to 1), scale-invariant, and standard in networking fairness work, so reviewers do not have to learn a bespoke metric. It is complemented by the max/min service ratio (Jain compresses near 1) and a windowed Jain series (a run can be fair on average while deeply unfair during a burst; the windowed minimum catches that).

Rejected: request-count fairness (length bias) and pure throughput shares (ignores that tenants demand different amounts; normalization by tenant weight handles weighted-share policies).

## Exact output lengths via ignore_eos

Scheduler load depends on token counts and timing, not on what the tokens say. Letting the model decide when to stop makes output length a property of sampled content, which differs across engines and quantizations and would confound every scheduling comparison. `ignore_eos: true` plus per-request `max_tokens` drawn from the tenant's distribution gives exact, seeded output lengths. The harness validates that realized output token counts equal targets and reports the mismatch fraction; silent truncation fails loudly.

Cost: generated text is meaningless, so this benchmark measures scheduling quality, not output quality. That is the point, and it is stated rather than hidden.

## Synthetic corpus prompts with unique prefixes

Prompts are token-windows into a seeded synthetic text corpus, sized with the target model's own tokenizer.

- Why synthetic: no license questions, no dataset download, byte-reproducible from the seed, and ASCII prose keeps decode/re-encode token drift to a couple of tokens.
- Why unique headers per request: identical or shared-prefix prompts hit the prefix cache, which changes prefill cost per request and silently converts a scheduling experiment into a caching experiment. Cache effects deserve their own scenario with controlled prefix sharing (roadmap), not accidental contamination of every scenario.
- Why not random token IDs: decoding arbitrary IDs produces text that re-tokenizes to a different length, and some IDs are special tokens.

## Lognormal length distributions

Public trace studies (BurstGPT, the Azure LLM inference traces) report heavy-tailed, roughly lognormal prompt and output lengths. Lognormal parameterized by mean and CV is the simplest distribution matching that shape, and every scenario's parameters are stated in its TOML rather than buried in code. Trace replay is the roadmap item that removes this modeling assumption entirely.

## Piecewise-homogeneous Poisson arrivals

Poisson is the standard null model for independent request arrival and is what `vllm bench serve` and genai-perf use. The noisy-neighbor burst is a piecewise rate change (base, burst, base), generated exactly by sampling each segment, rather than thinning, so the burst boundaries are sharp and seeded. Burstier-than-Poisson processes (gamma inter-arrivals, trace replay) are roadmap items; Poisson makes the first results conservative, since real bursty traffic is harsher than Poisson at equal mean rate.

## Greedy decoding, temperature 0

Sampling temperature does not affect scheduling load (output lengths are forced), so determinism is free realism: it removes one source of run-to-run variance without changing what is measured.

## The /v1/completions endpoint, not /v1/chat/completions

Chat endpoints apply a model-specific chat template server-side, so the same request produces different prompt token counts on different engines and template versions. The raw completions endpoint takes the prompt string as-is, which keeps prefill size identical across engines. Both vLLM and SGLang serve it.

## Clock choice: time.perf_counter everywhere

All timestamps (issuance, send, first token, completion, metrics scrapes) use `time.perf_counter()`. On Windows, `time.monotonic()` before Python 3.13 is `GetTickCount64` with 15.6 ms resolution; TTFT values quantize to that grid and sub-tick sleeps misbehave. `perf_counter` is QueryPerformanceCounter on Windows and `CLOCK_MONOTONIC` on Linux, sub-microsecond on both, and boot-anchored on both, which makes values comparable across the loadgen worker processes that share one start epoch. If that cross-process assumption were ever violated, schedule lag would explode and the validity invariant would mark the run invalid, so the assumption is checked on every run rather than trusted. The same resolution issue is why the mock engine paces token emission by absolute deadlines instead of per-token relative sleeps: relative sub-tick sleeps collapse to near zero on Windows and accumulate no error when converted to deadline form. This bug was caught during the first smoke run because TPOT read 0.0 ms; the records made it diagnosable in one step, which is the point of keeping raw per-request records.

## Per-run artifacts and validity-first reporting

Every run writes the raw per-request records, the resolved config, package and driver and engine versions, and the metric summary. A result that cannot be traced to its exact inputs is not a result. The analyzer prints an INVALID banner for runs failing the loadgen invariant; those runs are never quietly included in tables.

## Bootstrap CIs, with the caveat stated

p99 estimates from a few hundred requests are noisy. Percentile-bootstrap CIs over requests quantify that, but IID resampling understates uncertainty for autocorrelated queueing data. The CIs are therefore labeled optimistic; the cross-trial spread over 3 or more seeds is the honest variance estimate, and both are reported. Block bootstrap is a roadmap item.

## Mock engine as a test double

The integration tests and the demo need queueing dynamics without a GPU. A semaphore over batch slots plus per-token sleeps produces emergent queueing, head-of-line blocking, and noisy-neighbor effects with two tunable parameters. It is documented as a test double everywhere it appears; reporting its numbers as engine results would be a misuse, and the README says so.

## Hardware scope: one RTX 5070 Ti (16 GB), engines under WSL2

The phenomena under study (queue ordering, admission, preemption, priority handling) live in the engine scheduler, not in the silicon. Capacity-relative load keeps operating points comparable. What does not transfer from one consumer GPU: absolute latencies, KV-pressure regimes of multi-GPU replicas, and tensor-parallel interactions. These are listed as limitations, and the headline scenario is planned for a one-day H100 replication. The loadgen runs inside WSL2 next to the engine so the Windows/WSL2 network boundary does not add jitter to TTFT measurements; localhost inside the same WSL2 VM is a plain Linux loopback.
