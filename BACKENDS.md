# Provider backends

tenantbench measures multi-tenant isolation both on a controlled local engine (ground truth)
and on production APIs (in the wild). A *backend* maps one provider's streaming API onto the
single record contract the metrics layer consumes, so the same goodput / fairness / TTFT
analysis runs unchanged across the local engine and every API. See `RESEARCH_DIRECTION.md` for
why, `PHASE0_FINDINGS.md` for the verified per-provider facts.

## The contract

Every backend produces a `RequestRecord` (`src/tenantbench/backends/base.py`). The metric-bearing
fields are `sent_at_s`, `first_chunk_at_s`, `done_at_s`, `usage_prompt_tokens`,
`usage_output_tokens`, `status`, `http_status`, `finish_reason`. `metrics.py` reads these and is
provider-agnostic; it never changes when a backend is added.

**TTFT is defined identically for all backends**: the timestamp of the first streamed content
token minus the send timestamp, both on the worker's `perf_counter` clock. A backend that times
TTFT differently would silently corrupt the core metric, so each backend is validated against a
hand-timed call before use (`PHASE0_FINDINGS.md`).

## Backend selection

`EngineSpec.backend` (in the engine TOML) selects the backend. When unset it defaults from
`kind`, so existing local-engine configs are unchanged:

| `kind` | default `backend` |
|---|---|
| `vllm`, `sglang`, `mock`, `openai` | `openai_completions` |

`make_backend()` (`src/tenantbench/backends/__init__.py`) builds the backend in each worker
process. The worker (`loadgen.py`) is backend-agnostic: it opens the backend as an async context
manager, then calls `backend.send(req, start_at)` per scheduled request.

| backend | transport | status |
|---|---|---|
| `openai_completions` | aiohttp, `/v1/completions` SSE | implemented (local vLLM/SGLang, mock, OpenAI legacy) |
| `openai_chat` | aiohttp, `/v1/chat/completions` SSE | planned |
| `gemini` | aiohttp, `streamGenerateContent` SSE | planned |
| `bedrock` | boto3 `converse_stream` via thread pool | planned (smoke validated, see below) |

## Adding a provider engine config

A config file fully specifies a target. Example shape (fields beyond `name`/`kind`/`backend`
are backend-specific):

```toml
[engine]
name = "bedrock-nova-micro"
kind = "bedrock"
backend = "bedrock"
base_url = "bedrock://us-east-1"   # unused by boto3; satisfies the required field
region = "us-east-1"
```

The local engine configs (`configs/engines/vllm.toml`, `mock.toml`) need no `backend` field.

## Money safety (paid backends)

Every paid code path must:

1. be dry-runnable (`--dry-run` prints the plan and projected cost, sends nothing),
2. print projected cost (requests x tokens x verified price) before the first request,
3. enforce `--max-spend` and `--max-requests` caps,
4. read credentials from the environment / named profile only, never hardcoded.

`scripts/smoke_bedrock.py` is the reference for this pattern: it does a free control-plane check,
projects cost, and only sends with `--execute`.

## Bedrock specifics (verified 2026-06-15)

- **API**: `converse_stream` is the uniform path across Nova/Claude/Llama. TTFT = first
  `contentBlockDelta.delta.text`; the final `metadata` event carries
  `usage.{inputTokens,outputTokens,cacheReadInputTokens,cacheWriteInputTokens}` and
  `metrics.latencyMs` (server-side latency, recorded but not the TTFT source).
- **Model IDs**: Nova Micro runs on-demand with the base id `amazon.nova-micro-v1:0` (no
  inference profile). Newer models require a `us.`-prefixed regional inference profile; check
  `inferenceTypesSupported` per model.
- **Caching**: a `cachePoint` in the request; a hit is observable black-box as nonzero
  `cacheReadInputTokens`.
- **Auth**: named AWS profile `tenantbench`, region us-east-1, IAM `bedrock:InvokeModel*`
  (which also authorizes Converse/ConverseStream).
- **Output length**: the APIs have no `ignore_eos`, so `target_output_tokens` becomes a
  `maxTokens` cap and actual length comes from provider `usage`. `output_token_mismatch_frac` is
  therefore informational, not an invalidity signal, for API backends.
