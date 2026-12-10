"""Authenticated physical runtime liveness query; canonical Backend provenance vendored."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from smartsite_ai.source_resume_models import ResumeBinding

RuntimeState = Literal["RUNNING", "EXITED", "STOPPED", "RECONCILIATION_REQUIRED"]


class RuntimeStatusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    expectedRevision: int = Field(ge=1, le=2**53 - 1)
    generationBinding: ResumeBinding
