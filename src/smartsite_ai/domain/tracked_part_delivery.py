"""Combined transport outcome; only a matched Backend seal can advance a head."""

from typing import Annotated, Literal

from pydantic import Field

from smartsite_ai.domain.regions import _StrictFrozenModel
from smartsite_ai.domain.tracked_frame_result import TrackedFrameResult
from smartsite_ai.domain.tracked_raw_receipt import TrackedRawReceipt


class SealedDeliveryFrame(_StrictFrozenModel):
    status: Literal["SEALED"]
    result: TrackedFrameResult


class PendingDeliveryFrame(_StrictFrozenModel):
    status: Literal["PENDING"]
    reason: Literal[
        "PENDING_PARTS",
        "EARLIER_PENDING",
        "SOURCE_TRANSITION_REQUIRED",
        "SOURCE_GAP",
        "MISSING_PREDECESSOR",
    ]


class ReviewOnlyDeliveryFrame(_StrictFrozenModel):
    status: Literal["REVIEW_ONLY"]
    reason: Literal[
        "INCOMPLETE_COVERAGE",
        "SOURCE_REVIEW_ONLY",
        "PARTS_EXPIRED",
        "PREDECESSOR_EXPIRED",
        "CAPTURE_TIME_UNAVAILABLE",
        "LATE_SOURCE_SEQUENCE",
        "SEGMENT_SCOPE_CONFLICT",
        "SEGMENT_RETIRED",
        "SEGMENT_ALREADY_EXISTS",
        "INVALID_PREDECESSOR",
        "PREDECESSOR_REJECTED",
        "PREDECESSOR_FORK",
        "HEAD_UNAVAILABLE",
        "CAPTURE_REWIND",
        "CAPTURE_GAP_EXCEEDED",
        "TRUSTED_SOURCE_TRANSITION",
        "TERMINAL_REVIEW",
    ]


class TrackedPartDelivery(_StrictFrozenModel):
    schema_version: Literal["1.0.0"] = Field(alias="schemaVersion")
    kind: Literal["TRACKED_PART_DELIVERED"]
    receipt: TrackedRawReceipt
    frame: Annotated[
        SealedDeliveryFrame | PendingDeliveryFrame | ReviewOnlyDeliveryFrame,
        Field(discriminator="status"),
    ]
