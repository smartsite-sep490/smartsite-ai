"""Loss masks for the isolated hook/harness experiment."""

import pytest

from smartsite_ai.training.fall_gear_loss import fall_gear_bce


def test_partial_labels_never_teach_missing_hooks_or_harnesses():
    torch = pytest.importorskip("torch")
    logits = torch.zeros(4, 2, 2, requires_grad=True)
    targets = torch.zeros_like(logits)
    targets[0, 0, 0] = 0.8
    targets[1, 0, 1] = 0.9
    targets[3, 0, 0] = 0.8
    loss = fall_gear_bce(logits, targets, ["connector", "harness", "negative", "composite"])
    assert loss.shape == logits.shape
    loss.sum().backward()
    grad = logits.grad
    assert grad[0, 0, 0] < 0 and grad[0, 1, 0] == 0
    assert not grad[0, :, 1].any()
    assert not grad[1, :, 0].any()
    assert grad[1, 0, 1] < 0 and grad[1, 1, 1] > 0
    assert (grad[2] > 0).all()
    assert grad[3, 0, 0] < 0 and grad[3, 1, 0] > 0
    assert not grad[3, :, 1].any()


@pytest.mark.parametrize("scope", ["other", "negative", "harness"])
def test_rejects_unknown_or_conflicting_scope(scope):
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError):
        fall_gear_bce(torch.zeros(1, 1, 2), torch.tensor([[[1.0, 0.0]]]), [scope])


def test_cannot_train_core_detector_or_reuse_scope_across_batch():
    torch = pytest.importorskip("torch")
    for shape in [(1, 10, 15), (2, 10, 2), (1, 2)]:
        with pytest.raises(ValueError):
            fall_gear_bce(torch.zeros(shape), torch.zeros(shape), ["negative"])


def test_loss_matches_shuffled_source_paths_and_does_not_reuse_a_previous_batch(tmp_path):
    torch = pytest.importorskip("torch")
    from smartsite_ai.training.fall_gear_loss import ScopedClassification

    hook, belt = tmp_path / "a.jpg", tmp_path / "b.jpg"
    fn = ScopedClassification({str(hook): "connector", str(belt): "harness"})
    scores = torch.zeros(2, 2, 2)
    targets = scores.clone()
    targets[0, 0, 1] = 1
    targets[1, 0, 0] = 1
    with pytest.raises(RuntimeError):
        fn(scores, targets)
    with fn.for_images([str(belt), str(hook)]):
        assert fn(scores, targets).count_nonzero().item() == 3
        with pytest.raises(RuntimeError), fn.for_images([str(hook)]):
            pass
    with pytest.raises(ValueError), fn.for_images([str(hook), str(belt)]):
        fn(scores, targets)
    with pytest.raises(RuntimeError):
        fn(scores, targets)
    with pytest.raises(ValueError), fn.for_images([str(tmp_path / "other" / "a.jpg")]):
        pass


@pytest.mark.parametrize(
    "change",
    [
        {"names": {0: "fullbody-Harness", 1: "Lanyard-Hook"}},
        {"mosaic": 1},
        {"mixup": 0.1},
        {"cutmix": 0.1},
        {"copy_paste": 0.1},
    ],
)
def test_rejects_reversed_classes_and_mixed_image_supervision(change):
    from smartsite_ai.training.fall_gear_loss import check_training_inputs

    settings = dict(
        names={0: "Lanyard-Hook", 1: "fullbody-Harness"}, mosaic=0, mixup=0, cutmix=0, copy_paste=0
    )
    check_training_inputs(**settings)
    with pytest.raises(ValueError):
        check_training_inputs(**(settings | change))


def test_pinned_detector_backpropagates_only_reviewed_backgrounds():
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from smartsite_ai.training.fall_gear_loss import make_fall_gear_loss

    model = torch.nn.Linear(1, 1)
    model.names = {0: "Lanyard-Hook", 1: "fullbody-Harness"}
    model.args = SimpleNamespace(mosaic=0, mixup=0, cutmix=0, copy_paste=0, box=1, cls=1, dfl=1)
    model.model = [SimpleNamespace(nc=2, stride=torch.tensor([8]), reg_max=16)]
    criterion = make_fall_gear_loss(model, {"one": "connector", "two": "harness"})
    scores = torch.zeros(2, 2, 4, requires_grad=True)
    preds = {"boxes": torch.zeros(2, 64, 4), "scores": scores, "feats": [torch.zeros(2, 1, 2, 2)]}
    batch = {
        "batch_idx": torch.empty(0),
        "cls": torch.empty(0),
        "bboxes": torch.empty(0, 4),
        "im_file": ["two", "one"],
    }
    loss, _ = criterion(preds, batch)
    loss.sum().backward()
    assert (scores.grad[0, 1] > 0).all()
    assert not scores.grad[0, 0].any()
    assert not scores.grad[1].any()


def test_distant_hook_in_harness_photo_keeps_belt_background_without_penalizing_other_hooks():
    torch = pytest.importorskip("torch")
    logits = torch.zeros(1, 3, 2, requires_grad=True)
    targets = torch.tensor([[[0.95, 0.0], [0.0, 0.9], [0.0, 0.0]]])
    loss = fall_gear_bce(logits, targets, ["harness_with_connectors"])
    loss.sum().backward()
    assert logits.grad[0, 0, 0] < 0
    assert not logits.grad[0, 1:, 0].any()
    assert logits.grad[0, 1, 1] < 0
    assert (logits.grad[0, [0, 2], 1] > 0).all()


def test_reviewed_belt_on_incomplete_scene_does_not_create_background_gradients():
    torch = pytest.importorskip("torch")
    logits = torch.zeros(1, 3, 2, requires_grad=True)
    targets = torch.tensor([[[0.0, 0.95], [0.0, 0.9], [0.0, 0.0]]])
    fall_gear_bce(logits, targets, ["partial_harness"]).sum().backward()
    assert not logits.grad[0, :, 0].any()
    assert (logits.grad[0, :2, 1] < 0).all()
    assert logits.grad[0, 2, 1] == 0
    with pytest.raises(ValueError):
        fall_gear_bce(logits, targets.flip(-1), ["partial_harness"])
