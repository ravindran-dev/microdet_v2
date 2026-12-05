"""Regression tests for the MicroDet 0.1 correctness defects."""

import os

import pytest
import torch

from microdet import checkpoint, ops
from microdet.assigners import ASSIGNERS
from microdet.errors import ConfigError, ValidationFailure
from microdet.losses import DetectionLoss, distribution_focal_loss, iou_loss
from microdet.models import MODEL_CONFIGS, ModelConfig, build_model
from microdet.models.backbone import ShuffleNetV2, load_imagenet_weights

BUDGETS = {"microdet-n": (0, 2e6), "microdet-t": (2e6, 4e6), "microdet-s": (4e6, 8e6), "microdet-m": (8e6, 16e6)}


@pytest.mark.parametrize("name", MODEL_CONFIGS)
def test_variants_shapes_and_budgets(name):
    model = build_model(name, num_classes=5).eval()
    low, high = BUDGETS[name]
    assert low < sum(p.numel() for p in model.parameters()) < high
    with torch.no_grad():
        cls, reg, shapes = model(torch.zeros(1, 3, 128, 160))
    points = sum(h * w for h, w in shapes)
    assert cls.shape == (1, points, 5) and reg.shape == (1, points, 4 * 17)


def outputs_and_targets(num_classes=3):
    torch.manual_seed(0)
    model = build_model("microdet-n", num_classes=num_classes)
    cls, reg, shapes = model(torch.randn(2, 3, 128, 128))
    targets = [
        {"boxes": torch.tensor([[10.0, 10, 60, 90], [70, 20, 120, 50]]), "labels": torch.tensor([0, 2])},
        {"boxes": torch.tensor([[5.0, 5, 9, 9]]), "labels": torch.tensor([1])},  # smaller than a stride
    ]
    return model, cls, reg, shapes, targets


@pytest.mark.parametrize("part", ["cls", "box", "dfl"])
@pytest.mark.parametrize("assigner", ASSIGNERS)
def test_every_loss_part_produces_gradients(part, assigner):
    model, cls, reg, shapes, targets = outputs_and_targets()
    loss = DetectionLoss(model.cfg, assigner=assigner, w_cls=part == "cls", w_box=part == "box", w_dfl=part == "dfl")
    total, parts = loss(cls, reg, shapes, targets)
    assert parts["num_pos"] >= 3
    total.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert all(torch.isfinite(g).all() for g in grads)
    branch = model.head.cls_heads if part == "cls" else model.head.reg_heads
    assert sum(c.weight.grad.abs().sum() for c in branch) > 0


def test_empty_targets_are_stable():
    model, cls, reg, shapes, _ = outputs_and_targets()
    empty = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}
    total, parts = DetectionLoss(model.cfg)(cls, reg, shapes, [empty, empty])
    total.backward()
    assert torch.isfinite(total) and parts["num_pos"] == 0 and parts["box"] == 0


def test_label_out_of_range_is_rejected():
    model, cls, reg, shapes, targets = outputs_and_targets(num_classes=1)
    with pytest.raises(ValueError, match="out of range"):
        DetectionLoss(model.cfg)(cls, reg, shapes, targets)


@pytest.mark.parametrize("stride", [8, 16, 32])
def test_box_encoding_round_trip_per_stride(stride):
    """Distances are in stride units: encode, express as a distribution, decode to pixels."""
    model = build_model("microdet-n")
    shapes = [(640 // s, 640 // s) for s in model.cfg.strides]
    points, strides = ops.make_points(shapes, model.cfg.strides)
    index = (strides == stride).nonzero()[len((strides == stride).nonzero()) // 2, 0]
    target = torch.tensor([1.25, 2.0, 7.5, 12.75])  # beyond the legacy 7 px ceiling once scaled
    box = ops.distance2box(points[index], target * stride)
    reg = torch.full((len(points), 4, 17), -30.0)
    for side, value in enumerate(target):
        low = int(value)
        reg[:, side, low] = torch.log(low + 1 - value + 1e-12)
        reg[:, side, low + 1] = torch.log(value - low + 1e-12)
    boxes, _ = model.decode(torch.zeros(1, len(points), 1), reg.reshape(1, len(points), -1), shapes)
    assert torch.allclose(boxes[0, index], box, atol=1e-3)
    assert box[2] - box[0] > 14


def test_distribution_focal_loss_minimum_is_at_target():
    target = torch.tensor([[2.3, 0.0, 15.9, 40.0]])
    reg = torch.zeros(1, 4 * 17, requires_grad=True)
    optimiser = torch.optim.Adam([reg], lr=0.3)
    for _ in range(400):
        optimiser.zero_grad()
        distribution_focal_loss(reg, target).sum().backward()
        optimiser.step()
    assert torch.allclose(ops.dfl_expectation(reg), torch.tensor([[2.3, 0.0, 15.9, 15.99]]), atol=0.05)


@pytest.mark.parametrize("mode", ["giou", "diou", "ciou"])
def test_iou_losses(mode):
    box = torch.tensor([[0.0, 0, 10, 20]])
    assert iou_loss(box, box, mode).item() == pytest.approx(0, abs=1e-5)
    far = torch.tensor([[50.0, 50, 60, 70]], requires_grad=True)
    iou_loss(far, box, mode).sum().backward()
    assert far.grad.abs().sum() > 0  # still informative without overlap


@pytest.mark.parametrize("shape", [(333, 517), (1080, 1920), (50, 20)])
def test_letterbox_round_trip(shape):
    image, meta = ops.letterbox(torch.zeros(*shape, 3, dtype=torch.uint8).numpy(), (640, 640))
    assert image.shape == (640, 640, 3)
    boxes = torch.tensor([[1.0, 2, shape[1] - 3, shape[0] - 4]])
    there = torch.from_numpy(ops.boxes_to_input(boxes.numpy(), meta))
    assert torch.allclose(ops.boxes_to_original(there, meta), boxes, atol=1e-3)


def test_nms_keeps_classes_and_small_boxes():
    boxes = torch.tensor([[0.0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 23, 23]])
    scores = torch.tensor([[0.9, 0.0], [0.0, 0.8], [0.0, 0.7]])
    out = ops.postprocess(boxes, scores, conf=0.5)
    assert out[:, 5].tolist() == [0, 1, 1]  # class-aware; 3 px box survives by default
    assert len(ops.postprocess(boxes, scores, conf=0.5, agnostic=True)) == 2
    assert ops.postprocess(boxes, scores, conf=0.5, classes=[1])[:, 5].tolist() == [1, 1]
    assert ops.postprocess(boxes, scores, conf=[0.95, 0.75])[:, 5].tolist() == [1]
    assert ops.postprocess(boxes, scores, conf=0.99).shape == (0, 6)


def torchvision_style_state():
    from torchvision.models import shufflenet_v2_x1_0

    return shufflenet_v2_x1_0(weights=None).state_dict()


def test_imagenet_weights_fill_the_whole_backbone():
    backbone = ShuffleNetV2("1.0x")
    state = torchvision_style_state()
    assert load_imagenet_weights(backbone, state) == len(backbone.state_dict())
    assert torch.equal(backbone.stage2[0].branch2[0].conv.weight, state["stage2.0.branch2.0.weight"])
    with pytest.raises(RuntimeError):
        load_imagenet_weights(backbone, {k: v for k, v in state.items() if not k.startswith("stage4")})


def legacy_checkpoint(model):
    prefix = {"backbone.": "layers.0.module.", "neck.": "layers.1.module.", "head.": "layers.2.module."}
    return {
        "model": {prefix[k.split(".")[0] + "."] + k.split(".", 1)[1]: v for k, v in model.state_dict().items()},
        "epoch": 3,
        "best_metric": 0.0,
    }


def test_legacy_migration(tmp_path):
    source = build_model("microdet-n", reg_max=7, distance_units="pixel")
    torch.save(legacy_checkpoint(source), tmp_path / "old.ckpt")
    model, names, _ = checkpoint.load_model(tmp_path / "old.ckpt")
    assert names == ["person"] and model.cfg.reg_max == 7 and model.cfg.distance_units == "pixel"


class Payload:
    """An arbitrary object that safe loading must refuse."""


def test_checkpoint_loading_is_strict_and_safe(tmp_path, weights):
    data = checkpoint.read(weights)
    data["model"].pop("head.cls_heads.0.bias")
    torch.save(data, tmp_path / "missing.pt")
    with pytest.raises(ValidationFailure, match="do not match"):
        checkpoint.load_model(tmp_path / "missing.pt")

    torch.save({"model": Payload()}, tmp_path / "unsafe.pt")
    with pytest.raises(ValidationFailure, match="safely"):
        checkpoint.read(tmp_path / "unsafe.pt")
    (tmp_path / "corrupt.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(ValidationFailure):
        checkpoint.read(tmp_path / "corrupt.pt")


def test_unknown_config_keys_are_rejected():
    with pytest.raises(ConfigError, match="Unknown model config"):
        ModelConfig.from_dict({"exec": "rm -rf"})


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_saved_checkpoints_follow_the_umask(tmp_path):
    previous = os.umask(0o022)
    try:
        checkpoint.atomic_save({"a": 1}, tmp_path / "x.pt")
    finally:
        os.umask(previous)
    assert (tmp_path / "x.pt").stat().st_mode & 0o777 == 0o644


def test_error_analysis_explains_every_error():
    from microdet.evaluation import error_analysis

    gt = {
        "images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "b.jpg"}],
        "categories": [{"id": 5, "name": "cat"}, {"id": 7, "name": "dog"}],
        "annotations": [
            {"image_id": 1, "category_id": 5, "bbox": [0, 0, 10, 10]},  # found
            {"image_id": 1, "category_id": 5, "bbox": [100, 100, 10, 10]},  # only a low-score match
            {"image_id": 1, "category_id": 7, "bbox": [200, 0, 10, 10]},  # predicted as cat
            {"image_id": 2, "category_id": 7, "bbox": [0, 0, 10, 10]},  # poorly localised
            {"image_id": 2, "category_id": 7, "bbox": [300, 300, 10, 10]},  # nothing near it
        ],
    }

    def det(image, cid, box, score):
        return {"image_id": image, "category_id": cid, "bbox": box, "score": score}

    dets = [
        det(1, 5, [0, 0, 10, 10], 0.9),  # TP
        det(1, 5, [0, 0, 10, 10.5], 0.8),  # duplicate
        det(1, 5, [100, 100, 10, 10], 0.1),  # below conf
        det(1, 5, [200, 0, 10, 10], 0.7),  # wrong class
        det(2, 7, [5, 0, 10, 10], 0.6),  # IoU 1/3: localization
        det(2, 5, [500, 500, 10, 10], 0.95),  # background
    ]
    e = error_analysis(gt, dets, ["cat", "dog"], [5, 7], conf=0.25, iou=0.5)
    assert e["false_positives"] == {"background": 1, "localization": 1, "duplicate": 1, "classification": 1, "both": 0}
    assert e["false_negatives"] == {"missed": 1, "low_confidence": 1, "localization": 1, "classification": 0}
    m = e["confusion_matrix"]["matrix"]  # rows truth (cat, dog, background), columns prediction
    assert m == [[1, 0, 1], [1, 0, 2], [2, 1, 0]]
    cal = e["calibration"]
    assert cal["detections"] == 6 and sum(b["count"] for b in cal["bins"]) == 6
    assert 0 <= cal["expected_calibration_error"] <= 1 and cal["detections_above_conf"] == 5
    assert e["worst_images"] == [{"file": "b.jpg", "errors": 4}, {"file": "a.jpg", "errors": 3}]
    empty = error_analysis({**gt, "annotations": []}, [], ["cat", "dog"], [5, 7])
    assert empty["calibration"]["expected_calibration_error"] is None and empty["worst_images"] == []
