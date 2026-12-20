"""Draft control types; canonical Backend schemas are not vendored here yet."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator


class _FrozenBoundary(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class ResumeConfiguration(_FrozenBoundary):
    configurationVersion: int = Field(ge=1, le=2**53 - 1)
    viewRevision: int = Field(ge=1, le=2**53 - 1)
    bundleSha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class ResumeBinding(_FrozenBoundary):
    cameraId: str
    workerGenerationId: str
    streamSessionId: str

    @field_validator("cameraId", "workerGenerationId", "streamSessionId")
    @classmethod
    def canonical_uuid(cls, value: str) -> str:
        return str(UUID(value))


class CaptureOnly(_FrozenBoundary):
    mode: Literal["CAPTURE_ONLY"]


class ResumePrepare(_FrozenBoundary):
    commandId: str
    expectedRevision: int = Field(ge=0, le=2**53 - 1)
    generationBinding: ResumeBinding
    configuration: ResumeConfiguration | CaptureOnly
    purpose: Literal["LEASE_RENEWAL"] | None = Field(default=None, exclude_if=lambda v: v is None)
    expectedRuntimeState: Literal["EXITED", "RUNNING"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def require_capture_exit(self) -> "ResumePrepare":
        if (self.expectedRuntimeState == "RUNNING") != (self.purpose == "LEASE_RENEWAL"):
            raise ValueError("Running preparation requires a lease renewal")
        if self.expectedRuntimeState is not None and self.expectedRevision < 1:
            raise ValueError("A guarded owner needs a positive source revision")
        if isinstance(self.configuration, CaptureOnly) and self.expectedRuntimeState is None:
            raise ValueError("Capture recovery requires a guarded generation")
        return self

    @field_validator("purpose", "expectedRuntimeState", mode="before")
    @classmethod
    def explicit_exit_guard(cls, value: object) -> object:
        if value is None:
            raise ValueError("Explicit resume guards cannot be null")
        return value

    @field_validator("commandId")
    @classmethod
    def canonical_uuid(cls, value: str) -> str:
        return str(UUID(value))


class ResumeManifest(_FrozenBoundary):
    generationBinding: ResumeBinding
    configuration: ResumeConfiguration

    def require_configuration(self, configuration: ResumeConfiguration) -> None:
        """Call after authenticated bundle loading and before model/capture startup."""
        if configuration != self.configuration:
            raise ValueError("Expected camera configuration changed")


class CaptureReceipt(_FrozenBoundary):
    generationBinding: ResumeBinding
    configuration: CaptureOnly


saved_resume = TypeAdapter(ResumeManifest | CaptureReceipt)
