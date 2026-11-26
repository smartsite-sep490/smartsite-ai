"""Explicit opt-in Mask v2.1 camera policy configuration bundle decoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, field_validator

from smartsite_ai.domain.configuration_bundle import (
    MAX_CAMERA_CONFIGURATION_BUNDLE_REGIONS,
    PPE_ITEMS,
    PpeItem,
)
from smartsite_ai.domain.policy_configuration_bundle import (
    DisabledPpePolicy,
    InheritPpePolicy,
    _BaseCameraPolicyBundleRegion,
    _BaseCameraPolicyConfigurationBundle,
    _resolve_location_ppe_policy,
    _validate_unique_ppe_items,
)
from smartsite_ai.domain.regions import _StrictFrozenModel

MASK_POLICY_PPE_ITEMS: tuple[str, ...] = (*PPE_ITEMS, "MASK")
MaskPolicyPpeItem = PpeItem | Literal["MASK"]


class MaskExplicitPpePolicy(_StrictFrozenModel):
    """Explicit PPE policy accepting the 6-item Mask vocabulary while excluding Harness/Hook."""

    mode: Literal["EXPLICIT"]
    required_ppe: tuple[MaskPolicyPpeItem, ...] = Field(
        alias="requiredPpe", min_length=1, max_length=len(MASK_POLICY_PPE_ITEMS)
    )

    @field_validator("required_ppe")
    @classmethod
    def unique_items(cls, value: tuple[MaskPolicyPpeItem, ...]) -> tuple[MaskPolicyPpeItem, ...]:
        return _validate_unique_ppe_items(value)


MaskCameraPpePolicy = Annotated[
    MaskExplicitPpePolicy | DisabledPpePolicy,
    Field(discriminator="mode"),
]
MaskRegionPpePolicy = Annotated[
    MaskExplicitPpePolicy | DisabledPpePolicy | InheritPpePolicy,
    Field(discriminator="mode"),
]


@dataclass(frozen=True)
class MaskPpePolicyContribution:
    region_id: str | None
    source: Literal["CAMERA_DEFAULT", "REGION"]
    mode: Literal["EXPLICIT", "DISABLED", "INHERIT"]
    required_ppe: tuple[MaskPolicyPpeItem, ...]


@dataclass(frozen=True)
class MaskResolvedLocationPpePolicy:
    scope: Literal["CAMERA", "REGIONS"]
    required_ppe: tuple[MaskPolicyPpeItem, ...]
    contributions: tuple[MaskPpePolicyContribution, ...]


class MaskCameraPolicyConfigurationBundleRegion(_BaseCameraPolicyBundleRegion):
    """Region policy entry for canonical schemaVersion 2.1.0 bundles."""

    ppe_policy: MaskRegionPpePolicy = Field(alias="ppePolicy")


class MaskCameraPolicyConfigurationBundle(_BaseCameraPolicyConfigurationBundle):
    """Explicit opt-in v2.1.0 transport decoder; parsing does not activate Mask monitoring."""

    schema_version: Literal["2.1.0"] = Field(alias="schemaVersion")
    camera_ppe_policy: MaskCameraPpePolicy = Field(alias="cameraPpePolicy")
    regions: tuple[MaskCameraPolicyConfigurationBundleRegion, ...] = Field(
        max_length=MAX_CAMERA_CONFIGURATION_BUNDLE_REGIONS
    )

    def resolve_ppe_policy(
        self, containing_region_ids: tuple[str, ...]
    ) -> MaskResolvedLocationPpePolicy:
        """Resolve supplied Regions; does not prove geometry, wearing, or permission."""
        scope, required, entries = _resolve_location_ppe_policy(
            camera_ppe_policy=self.camera_ppe_policy,
            regions=self.regions,
            containing_region_ids=containing_region_ids,
        )
        contributions = tuple(
            MaskPpePolicyContribution(
                region_id=region_id,
                source=source,
                mode=mode,  # type: ignore[arg-type]
                required_ppe=items,  # type: ignore[arg-type]
            )
            for region_id, source, mode, items in entries
        )
        return MaskResolvedLocationPpePolicy(
            scope,
            required,  # type: ignore[arg-type]
            contributions,
        )


def parse_mask_camera_policy_configuration_bundle(
    payload: bytes,
) -> MaskCameraPolicyConfigurationBundle:
    """Explicit opt-in entry point for parsing unmodified v2.1.0 Mask policy bundle wire bytes."""
    return MaskCameraPolicyConfigurationBundle.from_wire_bytes(payload)


__all__ = [
    "MASK_POLICY_PPE_ITEMS",
    "MaskCameraPolicyConfigurationBundle",
    "MaskCameraPolicyConfigurationBundleRegion",
    "MaskCameraPpePolicy",
    "MaskExplicitPpePolicy",
    "MaskPolicyPpeItem",
    "MaskPpePolicyContribution",
    "MaskRegionPpePolicy",
    "MaskResolvedLocationPpePolicy",
    "parse_mask_camera_policy_configuration_bundle",
]
