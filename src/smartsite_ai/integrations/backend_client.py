import asyncio
import hashlib
import json
import re
import ssl
from collections.abc import Awaitable, Callable
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import UUID

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from smartsite_ai.config import Settings
from smartsite_ai.core.canonical_hash import compute_canonical_payload_hash
from smartsite_ai.domain.configuration_bundle import _reject_duplicate_json_keys
from smartsite_ai.domain.event_delivery_context import EventDeliveryContext
from smartsite_ai.domain.frame_evidence_receipt import FrameEvidenceReceipt
from smartsite_ai.domain.observations import TechnicalObservationEvent, validate_uuid_str
from smartsite_ai.domain.safety_face_drain import (
    SAFETY_FACE_DRAIN_ENDPOINT_PATH,
    SafetyFaceDrainRequest,
    SafetyFaceDrainResponse,
)
from smartsite_ai.domain.tracked_frame_result import TrackedFrameReferences, TrackedFrameResult
from smartsite_ai.domain.tracked_observations import validate_tracked_wire_event
from smartsite_ai.domain.tracked_part_delivery import SealedDeliveryFrame, TrackedPartDelivery
from smartsite_ai.domain.tracked_raw_receipt import TrackedRawReceipt
from smartsite_ai.integrations.worker_generation import WorkerGenerationCredential

DEFAULT_TIMEOUT = httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0)
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_FACTOR = 0.5
INGESTION_ENDPOINT_PATH = "/api/v1/integrations/ai/events"
BOUND_INGESTION_ENDPOINT_PATH = "/api/v1/integrations/ai/worker-events"


_PROCESS_KIND_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")


class BoundDeliveryCredentialUnavailable(RuntimeError):
    """The original event credential is unavailable; never substitute a newer one."""


class TransientBrowserFrameReadError(ValueError):
    """Raised when reading a browser frame fails due to a retryable transport/HTTP error."""


def _has_tls_error(exc: BaseException) -> bool:
    seen: set[int] = set()
    stack: list[BaseException | None] = [exc]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, ssl.SSLError) or any(
            isinstance(arg, ssl.SSLError) for arg in getattr(current, "args", ())
        ):
            return True
        stack.append(current.__cause__)
        stack.append(current.__context__)
    return False


class TrackedFrameRecoveryRequired(RuntimeError):
    """Backend marked a tracked frame terminal REVIEW_ONLY; source recovery is required."""

    reason: Literal["SOURCE_RECOVERY_REQUIRED"] = "SOURCE_RECOVERY_REQUIRED"

    def __init__(self) -> None:
        super().__init__("Tracked frame requires source recovery")


class SafetyFaceDrainHttpError(RuntimeError):
    """Redacted non-200 HTTP response from safety-face job drain."""

    def __init__(self, status_code: int, *, retry_after_seconds: float | None = None) -> None:
        super().__init__(f"Safety face drain returned HTTP {status_code}")
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


class SafetyFaceDrainTransportError(RuntimeError):
    """Redacted transport failure while calling safety-face job drain."""


def _parse_retry_after_seconds(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text or not text.isdigit():
        return None
    try:
        value = float(int(text))
    except ValueError:
        return None
    return value if value >= 0 else None


class BackendIngestionResponse(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", populate_by_name=False)

    event_id: str = Field(..., alias="eventId")
    status: Literal[
        "PROCESSED",
        "SKIPPED_CLOCK_SKEW",
        "SKIPPED_NO_CANDIDATE",
        "SKIPPED_UNKNOWN_CAMERA",
        "DUPLICATE_ACCEPTED",
    ]
    alert_ids: list[str] = Field(..., alias="alertIds")

    @field_validator("event_id")
    @classmethod
    def check_event_id(cls, value: str) -> str:
        return validate_uuid_str(value, "eventId")

    @field_validator("alert_ids")
    @classmethod
    def check_alert_ids(cls, values: list[str]) -> list[str]:
        return [validate_uuid_str(value, "alertIds") for value in values]

    def to_wire_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", by_alias=True)


class BackendClient:
    """Async HTTP client for dispatching observation events to the SmartSite backend.

    Guarantees:
    - Precise timeout (connect=5, read=10, write=5, pool=5).
    - Up to 4 total attempts (max_retries=3) with backoff (0.5s, 1.0s, 2.0s).
    - Retries ONLY TransportError, 408, 429, and 5xx.
    - Fails immediately without retry on non-retryable 4xx errors (400, 401, 403, 404, 409, etc.).
    - Never leaks service token in logs, repr, or exception messages.
    """

    def __init__(
        self,
        base_url: str | None,
        service_token: SecretStr | str | None,
        *,
        timeout: httpx.Timeout | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_func: Callable[[float], Awaitable[None]] | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
    ) -> None:
        if not base_url or not str(base_url).strip():
            raise ValueError("BackendClient requires a non-empty base_url")

        if service_token is None:
            raise ValueError("BackendClient requires a non-empty service_token")

        if isinstance(service_token, str):
            token_str = service_token.strip()
            if not token_str:
                raise ValueError("BackendClient requires a non-empty service_token")
            self._service_token = SecretStr(token_str)
        elif isinstance(service_token, SecretStr):
            if not service_token.get_secret_value().strip():
                raise ValueError("BackendClient requires a non-empty service_token")
            self._service_token = service_token
        else:
            raise ValueError("service_token must be a SecretStr or string")

        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")

        if backoff_factor < 0:
            raise ValueError("backoff_factor must be non-negative")

        raw_url = str(base_url).strip().rstrip("/")
        parsed_url = urlsplit(raw_url)
        allowed_path = parsed_url.path in ("", INGESTION_ENDPOINT_PATH)
        if (
            parsed_url.scheme not in ("http", "https")
            or not parsed_url.hostname
            or parsed_url.username is not None
            or parsed_url.password is not None
            or bool(parsed_url.query)
            or bool(parsed_url.fragment)
            or not allowed_path
        ):
            raise ValueError(
                "BackendClient base_url must be an HTTP(S) origin URL or exact ingestion endpoint"
            )
        self._base_url = raw_url
        self._timeout = timeout if timeout is not None else DEFAULT_TIMEOUT
        self._transport = transport
        self._sleep = sleep_func if sleep_func is not None else asyncio.sleep
        self._max_retries = max_retries
        self._backoff_factor = backoff_factor
        self._client: httpx.AsyncClient | None = None

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        timeout: httpx.Timeout | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_func: Callable[[float], Awaitable[None]] | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
    ) -> "BackendClient":
        """Instantiates client from application Settings.

        Fails explicitly if ingestion URL or service token is unconfigured.
        """
        if not settings.backend_ingestion_url:
            raise ValueError("Settings.backend_ingestion_url is not configured")
        if not settings.backend_service_token:
            raise ValueError("Settings.backend_service_token is not configured")

        return cls(
            base_url=settings.backend_ingestion_url,
            service_token=settings.backend_service_token,
            timeout=timeout,
            transport=transport,
            sleep_func=sleep_func,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
        )

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def service_token(self) -> SecretStr:
        return self._service_token

    @property
    def timeout(self) -> httpx.Timeout:
        return self._timeout

    @property
    def max_retries(self) -> int:
        return self._max_retries

    @property
    def backoff_factor(self) -> float:
        return self._backoff_factor

    def _resolve_url(self) -> str:
        if self._base_url.endswith(INGESTION_ENDPOINT_PATH):
            return self._base_url
        return f"{self._base_url}{INGESTION_ENDPOINT_PATH}"

    def _get_headers(self) -> dict[str, str]:
        # Build Authorization header dynamically only at request time to avoid plain state
        return {
            "Authorization": f"Bearer {self._service_token.get_secret_value()}",
            "Content-Type": "application/json",
        }

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def __aenter__(self) -> "BackendClient":
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.aclose()

    def __repr__(self) -> str:
        # Never include service token in string representation
        return (
            f"BackendClient(base_url={self._base_url!r}, "
            f"timeout={self._timeout!r}, max_retries={self._max_retries})"
        )

    async def post_event(
        self,
        event: TechnicalObservationEvent | dict[str, Any],
    ) -> dict[str, Any]:
        """Dispatches an observation event to the backend ingestion endpoint.

        Returns decoded JSON on 200/202 success.
        Retries on TransportError, 408, 429, and 5xx up to max_retries times.
        Immediately calls raise_for_status on all other 4xx errors without retrying.
        """
        if isinstance(event, TechnicalObservationEvent):
            validated_event = TechnicalObservationEvent.model_validate(event.to_wire_dict())
        elif isinstance(event, dict):
            validated_event = TechnicalObservationEvent.model_validate(event)
        else:
            raise TypeError(
                f"event must be TechnicalObservationEvent or dict, got {type(event).__name__}"
            )
        payload = validated_event.to_wire_dict()
        return await self._post_payload(
            validated_event.event_id, payload, self._resolve_url(), self._get_headers()
        )

    async def post_bound_event(
        self,
        event: TechnicalObservationEvent,
        context: EventDeliveryContext,
        credential: WorkerGenerationCredential,
    ) -> dict[str, Any]:
        """Deliver the original claim; Backend decides expiry/admission, not this sender.

        The credential may authenticate an old pending claim. It grants no right
        to open a new source or reuse an expired generation for processing.
        """
        event = TechnicalObservationEvent.model_validate(event.to_wire_dict())
        context = EventDeliveryContext.model_validate_json(context.model_dump_json(by_alias=True))
        if (
            not isinstance(credential, WorkerGenerationCredential)
            or credential.camera_id != context.camera_id
            or credential.worker_generation_id != context.worker_generation_id
            or credential.stream_session_id != context.stream_session_id
            or event.stream_session_id != context.stream_session_id
        ):
            raise BoundDeliveryCredentialUnavailable(
                "Original generation credential is unavailable"
            )
        origin = self._base_url.removesuffix(INGESTION_ENDPOINT_PATH)
        headers = self._get_headers()
        headers["x-worker-generation-secret"] = credential.secret.get_secret_value()
        return await self._post_payload(
            event.event_id,
            {
                "schemaVersion": "1.0.0",
                "context": context.model_dump(mode="json", by_alias=True),
                "event": event.to_wire_dict(),
            },
            f"{origin}{BOUND_INGESTION_ENDPOINT_PATH}",
            headers,
        )

    @staticmethod
    def _tracked_part_binding(
        credential: WorkerGenerationCredential, wire: bytes
    ) -> tuple[str, str, EventDeliveryContext, dict[str, Any]]:
        if not isinstance(wire, bytes):
            raise TypeError("Tracked part must be original bytes")
        if len(wire) > 1024 * 1024:
            raise ValueError("Tracked part exceeds Backend body limit")
        try:
            envelope = json.loads(wire, object_pairs_hook=_reject_duplicate_json_keys)
            if (
                set(envelope) != {"schemaVersion", "context", "event"}
                or envelope["schemaVersion"] != "1.0.0"
            ):
                raise ValueError("Invalid tracked part envelope")
            event = envelope["event"]
            validate_tracked_wire_event(event)
            context = EventDeliveryContext.model_validate(envelope["context"])
            event_id = validate_uuid_str(event["eventId"], "eventId")
            payload_hash = compute_canonical_payload_hash(event)
        except (KeyError, TypeError, ValueError):
            raise ValueError("Tracked part envelope is invalid") from None

        if (
            not isinstance(credential, WorkerGenerationCredential)
            or credential.camera_id != context.camera_id
            or credential.worker_generation_id != context.worker_generation_id
            or credential.stream_session_id != context.stream_session_id
            or event["streamSessionId"].lower() != context.stream_session_id
        ):
            raise BoundDeliveryCredentialUnavailable(
                "Original generation credential is unavailable"
            )
        return event_id, payload_hash, context, event

    async def post_tracked_part(
        self, credential: WorkerGenerationCredential, wire: bytes
    ) -> TrackedRawReceipt:
        """Send original validated bytes once; the durable outbox owns transient retry.

        Backend decides whether an original pending claim is still admissible.
        This delivery credential never authorizes a new source connection.
        """
        event_id, payload_hash, context, _event = self._tracked_part_binding(credential, wire)

        origin = self._base_url.removesuffix(INGESTION_ENDPOINT_PATH)
        headers = self._get_headers()
        headers["x-worker-generation-secret"] = credential.secret.get_secret_value()
        headers["accept-encoding"] = "identity"
        client = await self._get_client()
        async with client.stream(
            "POST",
            f"{origin}/api/v1/integrations/ai/tracked-parts",
            content=wire,
            headers=headers,
            follow_redirects=False,
        ) as response:
            body = await self._read_tracked_json(response, limit=4096, label="Tracked raw receipt")

        try:
            receipt = TrackedRawReceipt.model_validate(
                json.loads(body, object_pairs_hook=_reject_duplicate_json_keys)
            )
            receipt.require_match(event_id, payload_hash, context.binding_hash(payload_hash))
        except ValueError:
            raise ValueError("Tracked raw receipt is invalid or does not match") from None
        return receipt

    async def deliver_tracked_part(
        self,
        credential: WorkerGenerationCredential,
        wire: bytes,
        *,
        references: TrackedFrameReferences,
    ) -> TrackedPartDelivery:
        """Store and request admission in one call, keeping original retry bytes.

        Pending and review-only responses are receipts, never predecessor seals.
        The caller still owns durable head confirmation after receipt persistence.
        """
        event_id, payload_hash, context, event = self._tracked_part_binding(credential, wire)
        if not isinstance(references, TrackedFrameReferences):
            raise TypeError("Tracked frame references are required")
        if references.sequence_number != event["framePartition"]["sequenceNumber"]:
            raise ValueError("Tracked delivery sequence does not match the original frame")
        origin = self._base_url.removesuffix(INGESTION_ENDPOINT_PATH)
        headers = self._get_headers()
        headers["x-worker-generation-secret"] = credential.secret.get_secret_value()
        headers["accept-encoding"] = "identity"
        client = await self._get_client()
        async with client.stream(
            "POST",
            f"{origin}/api/v1/integrations/ai/tracked-parts/deliver",
            content=wire,
            headers=headers,
            follow_redirects=False,
        ) as response:
            if 300 <= response.status_code < 400:
                raise ValueError("Tracked part delivery must not redirect")
            body = await self._read_tracked_json(
                response, limit=1_048_576, label="Tracked part delivery"
            )
        try:
            delivered = TrackedPartDelivery.model_validate(
                json.loads(body, object_pairs_hook=_reject_duplicate_json_keys)
            )
            delivered.receipt.require_match(
                event_id, payload_hash, context.binding_hash(payload_hash)
            )
            if isinstance(delivered.frame, SealedDeliveryFrame):
                delivered.frame.result.require_match(
                    references.scope_sha256,
                    references.sequence_number,
                    references.subject_references(),
                    set(references.retired_segment_ids),
                )
        except ValueError:
            raise ValueError("Tracked part delivery is invalid or does not match") from None
        return delivered

    async def upload_tracked_frame(
        self, credential: WorkerGenerationCredential, wire: bytes, image: bytes
    ) -> FrameEvidenceReceipt:
        """Upload once; the durable tracked outbox owns retries and raw event admission."""
        if not isinstance(wire, bytes) or len(wire) > 1024 * 1024:
            raise ValueError("Tracked part must be bounded original bytes")
        if (
            not isinstance(image, bytes)
            or not 4 <= len(image) <= 1_048_576
            or not image.startswith(b"\xff\xd8")
            or not image.endswith(b"\xff\xd9")
        ):
            raise ValueError("Frame evidence is invalid")
        try:
            envelope = json.loads(wire, object_pairs_hook=_reject_duplicate_json_keys)
            if (
                set(envelope) != {"schemaVersion", "context", "event"}
                or envelope["schemaVersion"] != "1.0.0"
            ):
                raise ValueError()
            event = envelope["event"]
            validate_tracked_wire_event(event)
            context = EventDeliveryContext.model_validate(envelope["context"])
            event_id = validate_uuid_str(event["eventId"], "eventId")
            payload_hash = compute_canonical_payload_hash(event)
            digest = hashlib.sha256(image).hexdigest()
            if context.source_kind != "LIVE" or not any(
                item.get("kind") == "FRAME" and item.get("sha256") == digest
                for item in event.get("evidence", [])
            ):
                raise ValueError()
        except (KeyError, TypeError, ValueError):
            raise ValueError("Tracked evidence envelope is invalid") from None
        if (
            not isinstance(credential, WorkerGenerationCredential)
            or credential.camera_id != context.camera_id
            or credential.worker_generation_id != context.worker_generation_id
            or credential.stream_session_id != context.stream_session_id
            or event["streamSessionId"].lower() != context.stream_session_id
        ):
            raise BoundDeliveryCredentialUnavailable(
                "Original generation credential is unavailable"
            )
        headers = self._get_headers()
        headers.pop("Content-Type", None)
        headers.pop("content-type", None)
        headers["x-worker-generation-secret"] = credential.secret.get_secret_value()
        headers["accept-encoding"] = "identity"
        origin = self._base_url.removesuffix(INGESTION_ENDPOINT_PATH)
        client = await self._get_client()
        async with client.stream(
            "POST",
            f"{origin}/api/v1/integrations/ai/tracked-parts/evidence",
            headers=headers,
            data={
                "schemaVersion": "1.0.0",
                "event": json.dumps(event, ensure_ascii=False, allow_nan=False),
                "context": json.dumps(envelope["context"], ensure_ascii=False, allow_nan=False),
            },
            files={"frame": ("frame.jpg", image, "image/jpeg")},
            follow_redirects=False,
        ) as response:
            body = await self._read_tracked_json(
                response, limit=4096, label="Frame evidence receipt"
            )
        try:
            receipt = FrameEvidenceReceipt.model_validate(
                json.loads(body, object_pairs_hook=_reject_duplicate_json_keys)
            )
            receipt.require_match(
                event_id, payload_hash, context.binding_hash(payload_hash), digest
            )
        except ValueError:
            raise ValueError("Frame evidence receipt is invalid or does not match") from None
        return receipt

    @staticmethod
    async def _read_tracked_json(response: httpx.Response, *, limit: int, label: str) -> bytearray:
        response.raise_for_status()
        if (
            response.status_code != 200
            or response.headers.get("content-type", "").split(";", 1)[0] != "application/json"
            or response.headers.get("content-encoding", "identity") != "identity"
        ):
            raise ValueError(f"{label} has invalid response headers")
        body = bytearray()
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > limit:
                raise ValueError(f"{label} exceeds size limit")
            body.extend(chunk)
        return body

    async def read_browser_frame(
        self,
        site_id: UUID,
        camera_id: UUID,
        lease_id: UUID,
        after_sequence: int,
        reader_secret: SecretStr,
    ) -> dict[str, object] | None:
        """Read once from a previously assigned webcam lease."""
        if (
            not all(isinstance(item, UUID) for item in (site_id, camera_id, lease_id))
            or type(after_sequence) is not int
            or not 0 <= after_sequence <= 9_007_199_254_740_991
            or not isinstance(reader_secret, SecretStr)
            or not re.fullmatch(r"[A-Za-z0-9_-]{43}", reader_secret.get_secret_value())
        ):
            raise ValueError("Browser frame assignment is invalid")
        origin = self._base_url.removesuffix(INGESTION_ENDPOINT_PATH)
        parsed = urlsplit(origin)
        if parsed.scheme != "https" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Browser frame transport requires HTTPS")

        headers = self._get_headers()
        headers["x-browser-frame-reader-secret"] = reader_secret.get_secret_value()
        headers["accept-encoding"] = "identity"
        client = await self._get_client()
        url = (
            f"{origin}/api/v1/integrations/ai/sites/{site_id}/cameras/{camera_id}"
            f"/browser-uplink/{lease_id}/frame"
        )
        try:
            async with client.stream(
                "GET",
                url,
                params={"afterSequence": after_sequence},
                headers=headers,
                follow_redirects=False,
            ) as response:
                if response.status_code == 204:
                    return None
                body = await self._read_tracked_json(response, limit=182_000, label="Browser frame")
            packet = json.loads(body, object_pairs_hook=_reject_duplicate_json_keys)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in (408, 429) or 500 <= status < 600:
                raise TransientBrowserFrameReadError(
                    "Backend browser frame read temporarily unavailable"
                ) from None
            raise ValueError("Backend browser frame read failed") from None
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
            if _has_tls_error(exc):
                raise ValueError("Backend browser frame read failed") from None
            raise TransientBrowserFrameReadError(
                "Backend browser frame read temporarily unavailable"
            ) from None
        except (httpx.HTTPError, ValueError):
            raise ValueError("Backend browser frame read failed") from None
        if not isinstance(packet, dict):
            raise ValueError("Backend browser frame payload is invalid")
        return packet

    async def request_tracked_frame_progress(
        self,
        credential: WorkerGenerationCredential,
        frame_id: str,
    ) -> bool:
        """Request one bounded Backend admission pass after raw receipts.

        Only ``read_tracked_frame_result`` may advance head state.
        """
        if not isinstance(credential, WorkerGenerationCredential):
            raise BoundDeliveryCredentialUnavailable(
                "Original generation credential is unavailable"
            )
        frame_id = validate_uuid_str(frame_id, "frameId")
        origin = self._base_url.removesuffix(INGESTION_ENDPOINT_PATH)
        url = (
            f"{origin}/api/v1/integrations/ai/cameras/{credential.camera_id}"
            f"/generations/{credential.worker_generation_id}/sessions/{credential.stream_session_id}"
            f"/tracked-frames/{frame_id}/process"
        )
        headers = self._get_headers()
        headers.pop("Content-Type", None)
        headers.pop("content-type", None)
        headers["x-worker-generation-secret"] = credential.secret.get_secret_value()
        headers["accept-encoding"] = "identity"
        client = await self._get_client()
        async with client.stream("POST", url, headers=headers, follow_redirects=False) as response:
            if response.status_code in (404, 405):
                return False
            if 300 <= response.status_code < 400:
                raise ValueError("Tracked frame progress must not redirect")
            if response.status_code == 204:
                if response.headers.get("content-encoding", "identity") != "identity":
                    raise ValueError("Tracked frame progress has invalid response headers")
                async for chunk in response.aiter_bytes():
                    if chunk:
                        raise ValueError("Tracked frame progress returned unexpected content")
                return True
            response.raise_for_status()
            if response.status_code not in (200, 202):
                raise ValueError("Tracked frame progress returned unexpected status")
            if (
                response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                != "application/json"
                or response.headers.get("content-encoding", "identity") != "identity"
            ):
                raise ValueError("Tracked frame progress has invalid response headers")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > 65_536:
                    raise ValueError("Tracked frame progress exceeds size limit")
                body.extend(chunk)
        try:
            parsed = json.loads(body, object_pairs_hook=_reject_duplicate_json_keys)
        except (UnicodeDecodeError, ValueError):
            raise ValueError("Tracked frame progress response is invalid") from None
        if not isinstance(parsed, dict):
            raise ValueError("Tracked frame progress response is invalid")
        if "kind" in parsed:
            kind = parsed["kind"]
            if type(kind) is not str or _PROCESS_KIND_RE.fullmatch(kind) is None:
                raise ValueError("Tracked frame progress response is invalid")
        if "frame" in parsed:
            frame = parsed["frame"]
            if (
                response.status_code != 200
                or parsed.get("kind") != "TRACKED_FRAME_CHECKED"
                or set(parsed) != {"kind", "frame"}
                or not isinstance(frame, dict)
                or set(frame) != {"status"}
                or type(frame.get("status")) is not str
                or frame.get("status") != "REVIEW_ONLY"
            ):
                raise ValueError("Tracked frame progress response is invalid")
            raise TrackedFrameRecoveryRequired()
        return True

    async def read_tracked_frame_result(
        self,
        credential: WorkerGenerationCredential,
        frame_id: str,
        *,
        scope_sha256: str,
        sequence_number: str,
        subjects: dict[str, tuple[str, int]],
        retired_segment_ids: set[str],
    ) -> TrackedFrameResult | None:
        """Fetch one committed seal; an unavailable result does not advance tracking."""
        frame_id = validate_uuid_str(frame_id, "frameId")
        origin = self._base_url.removesuffix(INGESTION_ENDPOINT_PATH)
        url = (
            f"{origin}/api/v1/integrations/ai/cameras/{credential.camera_id}"
            f"/generations/{credential.worker_generation_id}/sessions/{credential.stream_session_id}"
            f"/tracked-frames/{frame_id}/result"
        )
        headers = self._get_headers()
        headers["x-worker-generation-secret"] = credential.secret.get_secret_value()
        headers["accept-encoding"] = "identity"
        client = await self._get_client()
        async with client.stream("GET", url, headers=headers, follow_redirects=False) as response:
            if response.status_code == 404:
                return None
            body = await self._read_tracked_json(
                response, limit=1024 * 1024, label="Tracked frame result"
            )
        try:
            result = TrackedFrameResult.model_validate(
                json.loads(body, object_pairs_hook=_reject_duplicate_json_keys)
            )
            result.require_match(scope_sha256, sequence_number, subjects, retired_segment_ids)
        except ValueError:
            raise ValueError("Tracked frame result is invalid or does not match") from None
        return result

    async def drain_safety_face_jobs(
        self,
        *,
        site_id: str,
        credential: WorkerGenerationCredential,
        context: EventDeliveryContext,
    ) -> SafetyFaceDrainResponse:
        """Trigger at most one bounded Backend safety-face job drain for a LIVE context."""
        if not isinstance(credential, WorkerGenerationCredential):
            raise BoundDeliveryCredentialUnavailable(
                "Original generation credential is unavailable"
            )
        request_payload = SafetyFaceDrainRequest(
            schemaVersion="1.0.0",
            siteId=site_id,
            context=context,
        )
        if (
            credential.camera_id != request_payload.context.camera_id
            or credential.worker_generation_id != request_payload.context.worker_generation_id
            or credential.stream_session_id != request_payload.context.stream_session_id
        ):
            raise ValueError("Safety face drain context does not match worker generation")

        origin = self._base_url.removesuffix(INGESTION_ENDPOINT_PATH)
        url = f"{origin}{SAFETY_FACE_DRAIN_ENDPOINT_PATH}"
        headers = self._get_headers()
        headers["x-worker-generation-secret"] = credential.secret.get_secret_value()
        headers["accept-encoding"] = "identity"
        encoded_body = json.dumps(
            request_payload.to_wire_dict(),
            separators=(",", ":"),
        ).encode("utf-8")
        client = await self._get_client()
        try:
            async with client.stream(
                "POST",
                url,
                content=encoded_body,
                headers=headers,
                follow_redirects=False,
            ) as response:
                status = response.status_code
                if 300 <= status < 400:
                    raise ValueError("Safety face drain must not redirect")
                if status != 200:
                    raise SafetyFaceDrainHttpError(
                        status,
                        retry_after_seconds=_parse_retry_after_seconds(
                            response.headers.get("retry-after")
                        ),
                    )
                if (
                    response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                    != "application/json"
                    or response.headers.get("content-encoding", "identity") != "identity"
                ):
                    raise ValueError("Safety face drain has invalid response headers")
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > 4_096:
                        raise ValueError("Safety face drain response exceeds size limit")
                    body.extend(chunk)
        except httpx.TransportError:
            raise SafetyFaceDrainTransportError("Safety face drain transport failed") from None

        try:
            parsed = json.loads(body, object_pairs_hook=_reject_duplicate_json_keys)
            return SafetyFaceDrainResponse.model_validate(parsed)
        except (UnicodeDecodeError, ValueError):
            raise ValueError("Safety face drain response is invalid") from None

    async def _post_payload(
        self, event_id: str, payload: dict[str, Any], url: str, headers: dict[str, str]
    ) -> dict[str, Any]:
        client = await self._get_client()

        total_attempts = self._max_retries + 1
        last_transport_error: httpx.TransportError | None = None

        for attempt in range(total_attempts):
            try:
                response = await client.post(url, json=payload, headers=headers)
            except httpx.TransportError as exc:
                last_transport_error = exc
                if attempt < self._max_retries:
                    delay = self._backoff_factor * (2**attempt)
                    await self._sleep(delay)
                    continue
                # Exhausted retries on network/transport error
                raise last_transport_error from None

            status = response.status_code

            # 1. Successful response (2xx) -> return decoded JSON
            if 200 <= status < 300:
                accepted = BackendIngestionResponse.model_validate(response.json())
                if accepted.event_id != event_id:
                    raise ValueError(
                        "Backend ingestion response eventId does not match the submitted event"
                    )
                return accepted.to_wire_dict()

            # 2. Retryable HTTP errors: 408 (Timeout), 429 (Too Many Requests), 5xx
            if status in (408, 429) or (500 <= status < 600):
                if attempt < self._max_retries:
                    delay = self._backoff_factor * (2**attempt)
                    await self._sleep(delay)
                    continue
                # Exhausted retries on retryable HTTP error
                response.raise_for_status()

            # 3. Non-retryable 4xx (400, 401, 403, 404, 409, 413, 422, etc.) or any other error
            response.raise_for_status()

        if last_transport_error is not None:
            raise last_transport_error
        raise RuntimeError("Unexpected termination of request retry loop")

    send_event = post_event
