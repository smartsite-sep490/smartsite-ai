"""Non-blocking background poller for Backend safety-face job draining."""

from __future__ import annotations

import asyncio
import logging
import math
import random
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from smartsite_ai.domain.event_delivery_context import EventDeliveryContext
from smartsite_ai.domain.safety_face_drain import SafetyFaceDrainResponse
from smartsite_ai.integrations.backend_client import (
    BoundDeliveryCredentialUnavailable,
    SafetyFaceDrainHttpError,
    SafetyFaceDrainTransportError,
)
from smartsite_ai.integrations.worker_generation import WorkerGenerationCredential

_LOGGER = logging.getLogger(__name__)

DEFAULT_POLL_INTERVAL_SECONDS = 2.0
DEFAULT_DISABLED_BACKOFF_SECONDS = 60.0
DEFAULT_MAX_TRANSIENT_BACKOFF_SECONDS = 30.0
_JITTER_RATIO = 0.2


class SafetyFaceDrainClientProtocol(Protocol):
    async def drain_safety_face_jobs(
        self,
        *,
        site_id: str,
        credential: WorkerGenerationCredential,
        context: EventDeliveryContext,
    ) -> SafetyFaceDrainResponse: ...


class _LiveContextPoller(Protocol):
    async def snapshot_live_delivery_context(self) -> EventDeliveryContext | None: ...


class _CameraPlanView(Protocol):
    @property
    def bound(self) -> object: ...

    @property
    def poller(self) -> _LiveContextPoller: ...

    @property
    def generation(self) -> WorkerGenerationCredential | None: ...


@dataclass(frozen=True, slots=True)
class SafetyFaceDrainClaim:
    site_id: str
    credential: WorkerGenerationCredential
    context: EventDeliveryContext


def _default_jitter(delay: float) -> float:
    if delay <= 0:
        return 0.0
    factor = 1.0 + random.uniform(-_JITTER_RATIO, _JITTER_RATIO)
    return max(0.05, delay * factor)


async def _default_wait(stop_event: asyncio.Event, timeout: float) -> None:
    if timeout <= 0 or stop_event.is_set():
        return
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=timeout)
    except TimeoutError:
        return


def build_live_claim_provider(
    plans: Sequence[_CameraPlanView],
    *,
    now_func: Callable[[], datetime] | None = None,
) -> Callable[[], Awaitable[SafetyFaceDrainClaim | None]] | None:
    """Build a round-robin LIVE-only active delivery context provider across runtime cameras."""

    eligible: list[tuple[str, WorkerGenerationCredential, _LiveContextPoller]] = []
    for plan in plans:
        bound = plan.bound
        source_config = getattr(bound, "source_config", None)
        entry = getattr(bound, "entry", None)
        tracked = getattr(entry, "tracked_v17", None)
        if (
            plan.generation is None
            or source_config is None
            or not getattr(source_config, "is_live", False)
            or tracked is None
        ):
            continue
        eligible.append((str(tracked.site_id).lower(), plan.generation, plan.poller))

    if not eligible:
        return None

    clock = now_func or (lambda: datetime.now(UTC))
    cursor = 0

    async def provide_claim() -> SafetyFaceDrainClaim | None:
        nonlocal cursor
        total = len(eligible)
        start = cursor % total
        for offset in range(total):
            idx = (start + offset) % total
            site_id, credential, poller = eligible[idx]
            try:
                credential.ensure_current(clock())
            except RuntimeError:
                continue
            context = await poller.snapshot_live_delivery_context()
            if context is None or context.source_kind != "LIVE":
                continue
            if (
                context.camera_id != credential.camera_id
                or context.worker_generation_id != credential.worker_generation_id
                or context.stream_session_id != credential.stream_session_id
            ):
                continue
            cursor = (idx + 1) % total
            return SafetyFaceDrainClaim(site_id=site_id, credential=credential, context=context)
        return None

    return provide_claim


class SafetyFaceJobPoller:
    """Poll Backend safety-face job drain independently of capture and inference.

    Lifecycle guarantees:
    - Never runs without an active LIVE delivery context (no REPLAY/idle-start polling).
    - Uses 2s cadence during normal IDLE/BUSY/PROCESSED operation and 60s backoff on DISABLED.
    - Stops terminally on HTTP 401/403 until the camera runtime generation is renewed.
    - Applies bounded exponential backoff + jitter on transient HTTP/transport failures.
    - Cancels immediately when stop_event is set or task is cancelled; never raises into
      sibling camera sessions.
    """

    def __init__(
        self,
        *,
        client: SafetyFaceDrainClientProtocol,
        claim_provider: Callable[[], Awaitable[SafetyFaceDrainClaim | None]],
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        disabled_backoff_seconds: float = DEFAULT_DISABLED_BACKOFF_SECONDS,
        max_transient_backoff_seconds: float = DEFAULT_MAX_TRANSIENT_BACKOFF_SECONDS,
        jitter_func: Callable[[float], float] | None = None,
        wait_func: Callable[[asyncio.Event, float], Awaitable[None]] | None = None,
    ) -> None:
        if not math.isfinite(poll_interval_seconds) or poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive and finite")
        if (
            not math.isfinite(disabled_backoff_seconds)
            or disabled_backoff_seconds < poll_interval_seconds
        ):
            raise ValueError("disabled_backoff_seconds must be finite and >= poll_interval_seconds")
        if (
            not math.isfinite(max_transient_backoff_seconds)
            or max_transient_backoff_seconds < poll_interval_seconds
        ):
            raise ValueError(
                "max_transient_backoff_seconds must be finite and >= poll_interval_seconds"
            )
        self._client = client
        self._claim_provider = claim_provider
        self._poll_interval = poll_interval_seconds
        self._disabled_backoff = disabled_backoff_seconds
        self._max_transient_backoff = max_transient_backoff_seconds
        self._jitter = jitter_func if jitter_func is not None else _default_jitter
        self._wait = wait_func if wait_func is not None else _default_wait
        self._terminal_auth_status: int | None = None

    @property
    def terminal_auth_status(self) -> int | None:
        return self._terminal_auth_status

    def _transient_delay(
        self, consecutive_failures: int, retry_after: float | None = None
    ) -> float:
        base = min(
            self._poll_interval * (2 ** max(0, consecutive_failures - 1)),
            self._max_transient_backoff,
        )
        if retry_after is not None and math.isfinite(retry_after) and retry_after >= 0:
            return min(max(retry_after, self._poll_interval), self._disabled_backoff)
        return self._jitter(base)

    async def run(self, stop_event: asyncio.Event) -> None:
        consecutive_transient_failures = 0
        while not stop_event.is_set():
            claim = await self._claim_provider()
            if stop_event.is_set():
                return
            if claim is None or claim.context.source_kind != "LIVE":
                await self._wait(stop_event, self._poll_interval)
                continue

            try:
                response = await self._client.drain_safety_face_jobs(
                    site_id=claim.site_id,
                    credential=claim.credential,
                    context=claim.context,
                )
            except asyncio.CancelledError:
                raise
            except SafetyFaceDrainHttpError as exc:
                status = exc.status_code
                if status in (401, 403):
                    self._terminal_auth_status = status
                    _LOGGER.warning(
                        "Safety face drain stopped due to authorization status=%d "
                        "camera_id=%s generation_id=%s; awaiting runtime renewal",
                        status,
                        claim.context.camera_id,
                        claim.context.worker_generation_id,
                    )
                    return
                if status in (404, 405, 501):
                    consecutive_transient_failures = 0
                    _LOGGER.info(
                        "Safety face drain endpoint unavailable status=%d; backing off %.1fs",
                        status,
                        self._disabled_backoff,
                    )
                    await self._wait(stop_event, self._disabled_backoff)
                    continue
                if status in (408, 429) or 500 <= status < 600:
                    consecutive_transient_failures += 1
                    delay = self._transient_delay(
                        consecutive_transient_failures,
                        retry_after=exc.retry_after_seconds,
                    )
                    _LOGGER.warning(
                        "Safety face drain transient HTTP status=%d; backoff=%.2fs",
                        status,
                        delay,
                    )
                    await self._wait(stop_event, delay)
                    continue
                # Non-retryable semantic 4xx (e.g. 400/409/422): wait for fresh context.
                consecutive_transient_failures = 0
                _LOGGER.warning(
                    "Safety face drain rejected status=%d camera_id=%s; awaiting fresh context",
                    status,
                    claim.context.camera_id,
                )
                await self._wait(stop_event, self._poll_interval)
                continue
            except (
                SafetyFaceDrainTransportError,
                BoundDeliveryCredentialUnavailable,
                TimeoutError,
                ValueError,
            ) as exc:
                consecutive_transient_failures += 1
                delay = self._transient_delay(consecutive_transient_failures)
                _LOGGER.warning(
                    "Safety face drain error_class=%s; backoff=%.2fs",
                    type(exc).__name__,
                    delay,
                )
                await self._wait(stop_event, delay)
                continue

            consecutive_transient_failures = 0
            if response.state == "DISABLED":
                await self._wait(stop_event, self._disabled_backoff)
            else:
                await self._wait(stop_event, self._poll_interval)


__all__ = [
    "DEFAULT_DISABLED_BACKOFF_SECONDS",
    "DEFAULT_MAX_TRANSIENT_BACKOFF_SECONDS",
    "DEFAULT_POLL_INTERVAL_SECONDS",
    "SafetyFaceDrainClaim",
    "SafetyFaceDrainClientProtocol",
    "SafetyFaceJobPoller",
    "build_live_claim_provider",
]
