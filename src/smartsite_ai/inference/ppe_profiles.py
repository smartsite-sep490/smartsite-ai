"""Immutable detector taxonomies, not model evaluation or release assertions."""

from dataclasses import dataclass
from typing import Literal

ExperimentalPpeProfile = Literal["native-ppe-10", "unified-ppe-15"]
SupplementalPpeProfile = Literal["nov26-12", "nov26-distance", "gloves-boots-four-class"]
SUPPLEMENTAL_PPE_PROFILES = ("nov26-12", "nov26-distance", "gloves-boots-four-class")
GLOVES_BOOTS_FOUR_CLASS_MAP = ((0, "Gloves"), (1, "NO-Gloves"), (2, "Boots"), (3, "NO-Boots"))
GogglesSupplementProfile = Literal[
    "nov26-goggles-only",
    "nov26-goggles-two-scale",
    "nov26-goggles-hand-refine",
    "nov26-goggles-two-scale-hand-refine",
]
GOGGLES_SUPPLEMENT_PROFILES = (
    "nov26-goggles-only",
    "nov26-goggles-two-scale",
    "nov26-goggles-hand-refine",
    "nov26-goggles-two-scale-hand-refine",
)
PresentOnlyObjectProfile = Literal["yoloe-present-mhh-3"]
MaskSupplementProfile = Literal["unified15-mask-only", "mask-two-class"]
MASK_SUPPLEMENT_PROFILES = ("unified15-mask-only", "mask-two-class")
MASK_TWO_CLASS_MAP = ((0, "Mask"), (1, "NO-Mask"))

MASK_ONLY_SUPPLEMENT_CLASSES: tuple[tuple[int, str], ...] = (
    (11, "Mask"),
    (12, "NO-Mask"),
)

# Fixed canonical PRESENT_ONLY object mapping for the single-pass 3-prompt YOLOE supplement.
# Indices 0..2 map strictly to canonical positive object classes (never core 0..4, never NO-Mask 12,
# never MISSING, and never wearing/anchorage/compliance decisions).
YOLOE_PRESENT_MHH_3_CANONICAL_MAP: tuple[tuple[int, tuple[int, str]], ...] = (
    (0, (11, "Mask")),
    (1, (13, "fullbody-Harness")),
    (2, (14, "Lanyard-Hook")),
)

NOV26_12_CLASS_MAP: tuple[tuple[int, str], ...] = (
    (0, "helmet"),
    (1, "gloves"),
    (2, "vest"),
    (3, "boots"),
    (4, "goggles"),
    (5, "Person"),
    (6, "no_helmet"),
    (7, "no_goggle"),
    (8, "no_gloves"),
    (9, "no_boots"),
    (10, "forklift"),
    (11, "no_vest"),
)


@dataclass(frozen=True, slots=True)
class PpeModelProfile:
    """Declared evidence families; absence never supplies an explicit negative."""

    name: str
    class_map: tuple[tuple[int, str], ...]
    present_items: tuple[str, ...]
    explicit_missing_items: tuple[str, ...]
    experimental: bool


LEGACY_PPE_5_PROFILE = PpeModelProfile(
    name="legacy-ppe-5",
    class_map=(
        (0, "Person"),
        (1, "Hardhat"),
        (2, "NO-Hardhat"),
        (3, "Safety Vest"),
        (4, "NO-Safety Vest"),
    ),
    present_items=("HARD_HAT", "SAFETY_VEST"),
    explicit_missing_items=("HARD_HAT", "SAFETY_VEST"),
    experimental=False,
)

NATIVE_PPE_10_PROFILE = PpeModelProfile(
    name="native-ppe-10",
    class_map=(
        (0, "Person"),
        (1, "Hardhat"),
        (2, "NO-Hardhat"),
        (3, "Safety Vest"),
        (4, "Gloves"),
        (5, "NO-Gloves"),
        (6, "Boots"),
        (7, "NO-Boots"),
        (8, "Goggles"),
        (9, "NO-Goggles"),
    ),
    present_items=("HARD_HAT", "SAFETY_VEST", "GLOVES", "BOOTS", "GOGGLES"),
    explicit_missing_items=("HARD_HAT", "GLOVES", "BOOTS", "GOGGLES"),
    experimental=True,
)

# Eight detector object families; only the existing five wearer observation
# families are eligible for the immutable technical ingestion contract.
UNIFIED_PPE_15_PROFILE = PpeModelProfile(
    name="unified-ppe-15",
    class_map=tuple(
        enumerate(
            (
                "Person",
                "Hardhat",
                "NO-Hardhat",
                "Safety Vest",
                "NO-Safety Vest",
                "Gloves",
                "NO-Gloves",
                "Boots",
                "NO-Boots",
                "Goggles",
                "NO-Goggles",
                "Mask",
                "NO-Mask",
                "fullbody-Harness",
                "Lanyard-Hook",
            )
        )
    ),
    present_items=NATIVE_PPE_10_PROFILE.present_items,
    explicit_missing_items=("HARD_HAT", "SAFETY_VEST", "GLOVES", "BOOTS", "GOGGLES"),
    experimental=True,
)


@dataclass(frozen=True, slots=True)
class ComposedRuntimeCapabilities:
    """Truthful capability summary derived from composed detector taxonomies."""

    core_profile: str
    wearer_policy_items: tuple[str, ...]
    object_preview_only_items: tuple[str, ...]
    supports_v18_mask_wire: bool


def composed_runtime_capabilities(
    *,
    experimental_model_profile: ExperimentalPpeProfile | None,
    supplement_model_profile: SupplementalPpeProfile | None,
    supplement_emit_negatives: bool,
    present_only_object_model_profile: PresentOnlyObjectProfile | None = None,
    mask_supplement_model_profile: MaskSupplementProfile | None = None,
) -> ComposedRuntimeCapabilities:
    """Derive actual runtime capabilities without silently claiming unified-15 core weights."""

    if experimental_model_profile is not None:
        if (
            supplement_model_profile is not None
            or present_only_object_model_profile is not None
            or mask_supplement_model_profile is not None
        ):
            raise ValueError("experimental profile cannot combine with supplemental profiles")
        profile = experimental_ppe_profile(experimental_model_profile)
        preview_only = (
            ("MASK", "FULL_BODY_HARNESS", "LANYARD_HOOK")
            if profile == UNIFIED_PPE_15_PROFILE
            else ()
        )
        return ComposedRuntimeCapabilities(
            core_profile=profile.name,
            wearer_policy_items=profile.present_items,
            object_preview_only_items=preview_only,
            supports_v18_mask_wire=profile == UNIFIED_PPE_15_PROFILE,
        )

    wearer_items: list[str] = ["HARD_HAT", "SAFETY_VEST"]
    preview_only_items: list[str] = []
    if supplement_model_profile in SUPPLEMENTAL_PPE_PROFILES:
        if supplement_emit_negatives:
            wearer_items.extend(("GLOVES", "BOOTS", "GOGGLES"))
        else:
            preview_only_items.extend(("GLOVES", "BOOTS", "GOGGLES"))
    elif supplement_model_profile is not None:
        raise ValueError("unsupported supplemental PPE profile")

    if mask_supplement_model_profile in MASK_SUPPLEMENT_PROFILES:
        if (
            supplement_model_profile not in SUPPLEMENTAL_PPE_PROFILES
            or not supplement_emit_negatives
        ):
            raise ValueError(
                "mask supplement profile requires a supplemental profile with emit_negatives=True"
            )
        wearer_items.append("MASK")
    elif mask_supplement_model_profile is not None:
        raise ValueError("unsupported mask supplement PPE profile")

    if present_only_object_model_profile == "yoloe-present-mhh-3":
        if mask_supplement_model_profile in MASK_SUPPLEMENT_PROFILES:
            preview_only_items.extend(("FULL_BODY_HARNESS", "LANYARD_HOOK"))
        else:
            preview_only_items.extend(("MASK", "FULL_BODY_HARNESS", "LANYARD_HOOK"))
    elif present_only_object_model_profile is not None:
        raise ValueError("unsupported present-only object profile")

    return ComposedRuntimeCapabilities(
        core_profile=LEGACY_PPE_5_PROFILE.name,
        wearer_policy_items=tuple(wearer_items),
        object_preview_only_items=tuple(preview_only_items),
        supports_v18_mask_wire=mask_supplement_model_profile in MASK_SUPPLEMENT_PROFILES,
    )


def experimental_ppe_profile(name: ExperimentalPpeProfile | None) -> PpeModelProfile:
    if name is None:
        return LEGACY_PPE_5_PROFILE
    if name == "native-ppe-10":
        return NATIVE_PPE_10_PROFILE
    if name == "unified-ppe-15":
        return UNIFIED_PPE_15_PROFILE
    raise ValueError("unsupported experimental PPE profile")
