"""Canonical draft request/response models for Backend safety-face job draining."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from smartsite_ai.domain.configuration_bundle import _validate_lowercase_uuid
from smartsite_ai.domain.event_delivery_context import EventDeliveryContext
from smartsite_ai.domain.regions import _StrictFrozenModel

SAFETY_FACE_DRAIN_ENDPOINT_PATH = "/api/v1/integrations/ai/safety-face/jobs/drain"
SafetyFaceDrainState = Literal["DISABLED", "IDLE", "BUSY", "PROCESSED"]


class SafetyFaceDrainRequest(_StrictFrozenModel):
    schema_version: Literal["1.0.0"] = Field(default="1.0.0", alias="schemaVersion")
    site_id: str = Field(alias="siteId")
    context: EventDeliveryContext

    @field_validator("site_id")
    @classmethod
    def validate_site_id(cls, value: str) -> str:
        return _validate_lowercase_uuid(value, field_name="siteId")

    @field_validator("context")
    @classmethod
    def validate_live_context(cls, value: EventDeliveryContext) -> EventDeliveryContext:
        if value.source_kind != "LIVE":
            raise ValueError("Safety face drain requires a LIVE delivery context")
        return value

    def to_wire_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", by_alias=True)


class SafetyFaceDrainResponse(_StrictFrozenModel):
    schema_version: Literal["1.0.0"] = Field(alias="schemaVersion")
    state: SafetyFaceDrainState
    processed: Literal[0, 1]

    @field_validator("processed", mode="before")
    @classmethod
    def validate_processed_integer(cls, value: object) -> object:
        if type(value) is not int or value not in (0, 1):
            raise ValueError("Safety face drain processed must be integer 0 or 1")
        return value

    @model_validator(mode="after")
    def validate_processed_matches_state(self) -> SafetyFaceDrainResponse:
        expected = 1 if self.state == "PROCESSED" else 0
        if self.processed != expected:
            raise ValueError("Safety face drain processed count does not match state")
        return self


__all__ = [
    "SAFETY_FACE_DRAIN_ENDPOINT_PATH",
    "SafetyFaceDrainRequest",
    "SafetyFaceDrainResponse",
    "SafetyFaceDrainState",
]
