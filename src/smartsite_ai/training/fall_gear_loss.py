"""Experimental per-image supervision for the two-class fall-gear specialist."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from torch import Tensor

Scope = Literal[
    "connector", "harness", "negative", "composite", "harness_with_connectors", "partial_harness"
]

# Columns are local detector IDs in the order Hook, Harness.
_LABELLED = {
    "partial_harness": (False, True),
    "connector": (True, False),
    "harness": (False, True),
    "harness_with_connectors": (True, True),
    "negative": (False, False),
    "composite": (True, False),
}
_BACKGROUND = {
    "partial_harness": (False, False),
    "connector": (False, False),
    "harness": (False, True),
    "harness_with_connectors": (False, True),
    "negative": (True, True),
    "composite": (True, False),
}


def fall_gear_bce(scores: Tensor, targets: Tensor, scopes: Sequence[Scope]) -> Tensor:
    """Mask unreviewed anchors. Keep the detector's box and DFL losses separate.

    Connector crops in original photographs are positive-only. Only a constructed
    composite on a checked background can supervise the other hook anchors.
    """
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits

    if (
        scores.ndim != 3
        or scores.shape != targets.shape
        or scores.shape[-1] != 2
        or not scopes
        or len(scopes) != scores.shape[0]
        or any(scope not in _LABELLED for scope in scopes)
    ):
        raise ValueError("Expected a known scope per two-class fall-gear sample")
    allowed = torch.tensor([_LABELLED[s] for s in scopes], device=scores.device)[:, None, :]
    background = torch.tensor([_BACKGROUND[s] for s in scopes], device=scores.device)[:, None, :]
    positive = targets > 0
    if (positive & ~allowed).any():
        raise ValueError("Positive target outside fall-gear annotation scope")
    return binary_cross_entropy_with_logits(scores, targets, reduction="none") * (
        positive | background
    )


class ScopedClassification:
    """Bind the exact shuffled image paths only during one detector loss call."""

    def __init__(self, inventory: Mapping[str, Scope]) -> None:
        self._inventory = dict(inventory)
        self._batch: tuple[Scope, ...] | None = None

    @contextmanager
    def for_images(self, paths: Sequence[str]) -> Iterator[None]:
        if self._batch is not None:
            raise RuntimeError("Cannot replace an active fall-gear batch")
        try:
            self._batch = tuple(self._inventory[path] for path in paths)
        except KeyError as error:
            raise ValueError("Unknown fall-gear training image") from error
        try:
            yield
        finally:
            self._batch = None

    def __call__(self, scores: Tensor, targets: Tensor) -> Tensor:
        if self._batch is None:
            raise RuntimeError("Missing fall-gear supervision scope")
        return fall_gear_bce(scores, targets, self._batch)


def check_training_inputs(
    *, names: Mapping[int, str], mosaic: float, mixup: float, cutmix: float, copy_paste: float
) -> None:
    """Each sample must have exactly one annotation scope."""
    if names != {0: "Lanyard-Hook", 1: "fullbody-Harness"}:
        raise ValueError("Expected hook then harness in the specialist detector")
    if any(value != 0 for value in (mosaic, mixup, cutmix, copy_paste)):
        raise ValueError("Image mixing invalidates per-image supervision")


def make_fall_gear_loss(model, inventory: Mapping[str, Scope]):
    """Construct the pinned YOLO11 specialist criterion only for offline training."""
    from importlib.metadata import version

    from smartsite_ai.evaluation.provider_validation import PINNED_ULTRALYTICS_VERSION

    if version("ultralytics") != PINNED_ULTRALYTICS_VERSION:
        raise RuntimeError("Unsupported Ultralytics detection loss API")
    check_training_inputs(
        names=model.names,
        mosaic=model.args.mosaic,
        mixup=model.args.mixup,
        cutmix=model.args.cutmix,
        copy_paste=model.args.copy_paste,
    )
    from ultralytics.utils.loss import v8DetectionLoss

    class SpecialistLoss(v8DetectionLoss):
        def __call__(self, preds, batch):
            with self.bce.for_images(batch["im_file"]):
                return super().__call__(preds, batch)

    criterion = SpecialistLoss(model)
    criterion.bce = ScopedClassification(inventory)
    return criterion
