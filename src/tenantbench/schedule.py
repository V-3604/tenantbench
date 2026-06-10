"""Build the complete, seeded request schedule for a scenario before any worker starts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tenantbench.arrivals import generate_arrivals, tenant_rng
from tenantbench.config import ScenarioSpec
from tenantbench.workload import Corpus, TokenizerLike, build_prompt, sample_length


@dataclass(frozen=True)
class ScheduledRequest:
    index: int
    tenant: str
    issue_at_s: float
    prompt: str
    target_prompt_tokens: int
    target_output_tokens: int
    priority: str | None


def build_schedule(
    scenario: ScenarioSpec,
    total_rps: float,
    seed: int,
    tokenizer: TokenizerLike,
    limit: int | None = None,
) -> list[ScheduledRequest]:
    """All requests for one run, sorted by issue time.

    Generation order is deterministic in (scenario, total_rps, seed) and independent
    of worker count: every random draw uses a tenant-and-purpose-keyed RNG stream.
    """
    per_tenant: list[tuple[int, list[float], list[int], list[int]]] = []
    max_prompt = 0
    for tenant_index, tenant in enumerate(scenario.tenants):
        rate = tenant.rate_fraction * total_rps
        arrivals = generate_arrivals(
            tenant.arrival, rate, scenario.duration_s, tenant_rng(seed, tenant_index, "arrivals")
        )
        prompt_rng = tenant_rng(seed, tenant_index, "prompt_len")
        output_rng = tenant_rng(seed, tenant_index, "output_len")
        prompt_lens = [sample_length(tenant.prompt_tokens, prompt_rng) for _ in arrivals]
        output_lens = [sample_length(tenant.output_tokens, output_rng) for _ in arrivals]
        if prompt_lens:
            max_prompt = max(max_prompt, max(prompt_lens))
        per_tenant.append((tenant_index, arrivals, prompt_lens, output_lens))

    corpus = Corpus(tokenizer, tenant_rng(seed, 0, "corpus"), min_tokens=max_prompt + 64)

    requests: list[ScheduledRequest] = []
    for tenant_index, arrivals, prompt_lens, output_lens in per_tenant:
        tenant = scenario.tenants[tenant_index]
        prompt_rng = tenant_rng(seed, tenant_index, "corpus")
        for issue_at, p_len, o_len in zip(arrivals, prompt_lens, output_lens, strict=True):
            prompt = build_prompt(
                corpus, tokenizer, p_len, prompt_rng, tenant.bust_prefix, tenant.name
            )
            requests.append(
                ScheduledRequest(
                    index=-1,
                    tenant=tenant.name,
                    issue_at_s=issue_at,
                    prompt=prompt,
                    target_prompt_tokens=p_len,
                    target_output_tokens=o_len,
                    priority=tenant.priority,
                )
            )

    requests.sort(key=lambda r: r.issue_at_s)
    if limit is not None:
        requests = requests[:limit]
    return [
        ScheduledRequest(
            index=i,
            tenant=r.tenant,
            issue_at_s=r.issue_at_s,
            prompt=r.prompt,
            target_prompt_tokens=r.target_prompt_tokens,
            target_output_tokens=r.target_output_tokens,
            priority=r.priority,
        )
        for i, r in enumerate(requests)
    ]


def schedule_summary(scenario: ScenarioSpec, requests: list[ScheduledRequest]) -> dict:
    """Counts and token totals for dry-run output and config logging."""
    per_tenant: dict[str, dict[str, float]] = {}
    for tenant in scenario.tenants:
        rows = [r for r in requests if r.tenant == tenant.name]
        per_tenant[tenant.name] = {
            "requests": len(rows),
            "prompt_tokens": int(np.sum([r.target_prompt_tokens for r in rows])) if rows else 0,
            "output_tokens": int(np.sum([r.target_output_tokens for r in rows])) if rows else 0,
        }
    return {
        "total_requests": len(requests),
        "duration_s": scenario.duration_s,
        "per_tenant": per_tenant,
    }
