"""The Backend contract.

Every backend maps one provider's streaming API onto a single RequestRecord, the contract
metrics.py consumes. TTFT is defined identically for all backends: the timestamp of the first
streamed content token minus the send timestamp, both on the worker's perf_counter clock.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from tenantbench.schedule import ScheduledRequest


@dataclass
class RequestRecord:
    index: int
    tenant: str
    worker_id: int
    scheduled_at_s: float
    sent_at_s: float | None
    first_chunk_at_s: float | None
    done_at_s: float | None
    target_prompt_tokens: int
    target_output_tokens: int
    usage_prompt_tokens: int | None
    usage_output_tokens: int | None
    num_chunks: int
    status: str
    http_status: int | None
    finish_reason: str | None
    error_detail: str | None


class Backend(ABC):
    async def __aenter__(self) -> Backend:
        await self.open()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    async def open(self) -> None:  # noqa: B027  optional hook, not every backend has setup
        """Set up client/session state. Default no-op."""

    async def close(self) -> None:  # noqa: B027  optional hook, not every backend has teardown
        """Tear down client/session state. Default no-op."""

    @abstractmethod
    async def send(self, req: ScheduledRequest, start_at: float) -> RequestRecord:
        """Issue one streaming request and return its RequestRecord."""
