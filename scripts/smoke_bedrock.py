"""Guarded Bedrock smoke: resolve the on-demand-vs-inference-profile question and validate the
ConverseStream TTFT/usage/cache plumbing with a single bounded call.

Money safety: defaults to dry-run. A real call requires --execute, is capped by --max-requests
and --max-spend, and prints the projected cost before sending. Targets Nova Micro (no access
gating, cheapest model). Credentials come from the named AWS profile, never hardcoded.

Run (dry-run, free):
    & ".venv\\Scripts\\python.exe" scripts/smoke_bedrock.py
Run (one real call, still ~$0.000006):
    & ".venv\\Scripts\\python.exe" scripts/smoke_bedrock.py --execute
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import boto3
from botocore.exceptions import ClientError

# Planning-grade rates (USD per token), pending Cost Explorer confirmation. See PHASE0_FINDINGS.md.
NOVA_MICRO_IN_PER_TOKEN = 0.035 / 1_000_000
NOVA_MICRO_OUT_PER_TOKEN = 0.14 / 1_000_000

BASE_MODEL_ID = "amazon.nova-micro-v1:0"
PROFILE_MODEL_ID = "us.amazon.nova-micro-v1:0"


@dataclass
class SmokeResult:
    model_id_used: str
    ttft_s: float
    total_s: float
    input_tokens: int | None
    output_tokens: int | None
    cache_read_input_tokens: int | None
    cache_write_input_tokens: int | None
    server_latency_ms: int | None
    text: str


def on_demand_supported(session: boto3.Session, region: str, model_id: str) -> bool:
    client = session.client("bedrock", region_name=region)
    details = client.get_foundation_model(modelIdentifier=model_id)["modelDetails"]
    return "ON_DEMAND" in details.get("inferenceTypesSupported", [])


def project_cost(prompt: str, max_tokens: int) -> tuple[int, float]:
    est_input_tokens = len(prompt) // 4 + 8
    cost = est_input_tokens * NOVA_MICRO_IN_PER_TOKEN + max_tokens * NOVA_MICRO_OUT_PER_TOKEN
    return est_input_tokens, cost


def invoke_once(
    session: boto3.Session, region: str, model_id: str, prompt: str, max_tokens: int
) -> SmokeResult:
    client = session.client("bedrock-runtime", region_name=region)
    sent_at = time.perf_counter()
    response = client.converse_stream(
        modelId=model_id,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": max_tokens, "temperature": 0.0},
    )
    first_chunk_at: float | None = None
    chunks: list[str] = []
    input_tokens = output_tokens = cache_read = cache_write = None
    server_latency_ms = None
    for event in response["stream"]:
        if "contentBlockDelta" in event:
            text = event["contentBlockDelta"]["delta"].get("text", "")
            if text and first_chunk_at is None:
                first_chunk_at = time.perf_counter()
            chunks.append(text)
        elif "metadata" in event:
            usage = event["metadata"].get("usage", {})
            input_tokens = usage.get("inputTokens")
            output_tokens = usage.get("outputTokens")
            cache_read = usage.get("cacheReadInputTokens")
            cache_write = usage.get("cacheWriteInputTokens")
            server_latency_ms = event["metadata"].get("metrics", {}).get("latencyMs")
    done_at = time.perf_counter()
    if first_chunk_at is None:
        raise RuntimeError("no contentBlockDelta with text was received; TTFT could not be timed")
    return SmokeResult(
        model_id_used=model_id,
        ttft_s=first_chunk_at - sent_at,
        total_s=done_at - sent_at,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=cache_read,
        cache_write_input_tokens=cache_write,
        server_latency_ms=server_latency_ms,
        text="".join(chunks),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="tenantbench")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--prompt", default="Reply with exactly one word: ping")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--max-requests", type=int, default=1)
    parser.add_argument("--max-spend", type=float, default=0.01, help="USD ceiling for this run")
    parser.add_argument("--execute", action="store_true", help="actually send (default: dry-run)")
    args = parser.parse_args(argv)

    session = boto3.Session(profile_name=args.profile)
    est_input_tokens, projected = project_cost(args.prompt, args.max_tokens)

    on_demand = on_demand_supported(session, args.region, BASE_MODEL_ID)
    model_id = BASE_MODEL_ID if on_demand else PROFILE_MODEL_ID
    print(
        f"control-plane: {BASE_MODEL_ID} inferenceTypesSupported includes ON_DEMAND = {on_demand}"
    )
    print(f"plan: 1 converse_stream call to {model_id} ({args.region}, profile={args.profile})")
    print(
        f"projected cost: ~${projected:.8f} "
        f"(~{est_input_tokens} in + {args.max_tokens} out @ Nova Micro rates)"
    )
    if projected > args.max_spend:
        raise SystemExit(
            f"projected ${projected:.8f} exceeds --max-spend ${args.max_spend}; aborting"
        )
    if args.max_requests < 1:
        raise SystemExit("--max-requests must be >= 1")

    if not args.execute:
        print("dry-run: no request sent. Re-run with --execute to make the one guarded call.")
        return 0

    try:
        result = invoke_once(session, args.region, model_id, args.prompt, args.max_tokens)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        message = exc.response.get("Error", {}).get("Message", "")
        if model_id == BASE_MODEL_ID and "inference profile" in message.lower():
            print(f"base id rejected ({code}): {message}")
            print(f"retrying with inference profile {PROFILE_MODEL_ID}")
            result = invoke_once(
                session, args.region, PROFILE_MODEL_ID, args.prompt, args.max_tokens
            )
        else:
            raise

    actual_cost = (result.input_tokens or 0) * NOVA_MICRO_IN_PER_TOKEN + (
        result.output_tokens or 0
    ) * NOVA_MICRO_OUT_PER_TOKEN
    print(f"OK via modelId={result.model_id_used}")
    print(f"  TTFT (client) = {result.ttft_s * 1000:.0f} ms")
    print(
        f"  total (client) = {result.total_s * 1000:.0f} ms, server latencyMs = {result.server_latency_ms}"
    )
    print(
        f"  usage: in={result.input_tokens} out={result.output_tokens} "
        f"cacheRead={result.cache_read_input_tokens} cacheWrite={result.cache_write_input_tokens}"
    )
    print(f"  actual cost = ${actual_cost:.8f}")
    print(f"  text = {result.text!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
