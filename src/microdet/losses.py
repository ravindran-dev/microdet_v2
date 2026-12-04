"""Quality focal, distribution focal and IoU-family losses."""

import math

import torch
import torch.nn.functional as F

from . import ops
from .assigners import ASSIGNERS


def quality_focal_loss(logits, target, beta=2.0):
    """Element-wise QFL; ``target`` is in [0, 1] (IoU quality for positives, else 0)."""
    logits, target = logits.float(), target.float()
    weight = (target - logits.sigmoid()).abs().pow(beta)
    return F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight


def distribution_focal_loss(reg, target):
    """``reg`` [N, 4 * bins], ``target`` [N, 4] in [0, bins - 1]. Returns [N]."""
    bins = reg.shape[-1] // 4
    target = target.clamp(0, bins - 1 - 0.01)
    left = target.long()
    right_weight = target - left
    logp = reg.float().reshape(-1, 4, bins).log_softmax(-1)
    loss = -(
        logp.gather(2, left[..., None])[..., 0] * (1 - right_weight)
        + logp.gather(2, (left + 1)[..., None])[..., 0] * right_weight
    )
    return loss.mean(1)


def iou_loss(pred, target, mode="giou", eps=1e-7):
    """Aligned GIoU / DIoU / CIoU loss for [N, 4] boxes."""
    wh = (torch.minimum(pred[:, 2:], target[:, 2:]) - torch.maximum(pred[:, :2], target[:, :2])).clamp(0)
    inter = wh.prod(1)
    pwh = (pred[:, 2:] - pred[:, :2]).clamp(0)
    twh = (target[:, 2:] - target[:, :2]).clamp(0)
    union = pwh.prod(1) + twh.prod(1) - inter
    iou = inter / (union + eps)
    enclose = (torch.maximum(pred[:, 2:], target[:, 2:]) - torch.minimum(pred[:, :2], target[:, :2])).clamp(0)
    if mode == "giou":
        area = enclose.prod(1)
        return 1 - (iou - (area - union) / (area + eps))
    if mode not in ("diou", "ciou"):
        raise ValueError(f"Unknown IoU loss {mode!r}")
    diag = enclose.pow(2).sum(1) + eps
    centre = ((pred[:, :2] + pred[:, 2:] - target[:, :2] - target[:, 2:]) / 2).pow(2).sum(1)
    loss = 1 - iou + centre / diag
    if mode == "ciou":
        v = (
            4
            / math.pi**2
            * (torch.atan(twh[:, 0] / (twh[:, 1] + eps)) - torch.atan(pwh[:, 0] / (pwh[:, 1] + eps))) ** 2
        )
        with torch.no_grad():
            alpha = v / (1 - iou + v + eps)
        loss = loss + alpha * v
    return loss


class DetectionLoss:
    def __init__(self, model_cfg, assigner="tal", iou_mode="giou", w_cls=1.0, w_box=2.0, w_dfl=0.25):
        self.cfg = model_cfg
        self.assigner = ASSIGNERS[assigner]()
        self.iou_mode = iou_mode
        self.w_cls, self.w_box, self.w_dfl = w_cls, w_box, w_dfl

    def __call__(self, cls, reg, shapes, targets):
        """``targets``: list of {"boxes": [G, 4] input pixels, "labels": [G]}."""
        cls, reg = cls.float(), reg.float()
        points, strides = ops.make_points(shapes, self.cfg.strides, cls.device)
        scale = strides[:, None] if self.cfg.distance_units == "stride" else torch.ones_like(strides[:, None])
        # Decoded with gradients: the IoU loss must reach the regression branch.
        pred_boxes = ops.distance2box(points, ops.dfl_expectation(reg) * scale)
        cls_target = torch.zeros_like(cls)
        box_terms, dfl_terms, weights = [], [], []
        num_pos = 0
        for b, target in enumerate(targets):
            boxes = target["boxes"].to(cls.device).float()
            labels = target["labels"].to(cls.device).long()
            if labels.numel() and (labels.min() < 0 or labels.max() >= cls.shape[2]):
                raise ValueError(f"Label out of range for a {cls.shape[2]}-class model")
            index, quality = self.assigner(
                points, strides, cls[b].detach().sigmoid(), pred_boxes[b].detach(), boxes, labels
            )
            pos = (index >= 0).nonzero().flatten()
            if pos.numel() == 0:
                continue
            matched = boxes[index[pos]]
            q = quality[pos]
            cls_target[b, pos, labels[index[pos]]] = q
            box_terms.append(iou_loss(pred_boxes[b, pos], matched, self.iou_mode) * q)
            distances = ops.box2distance(points[pos], matched) / scale[pos]
            dfl_terms.append(distribution_focal_loss(reg[b, pos], distances) * q)
            weights.append(q)
            num_pos += pos.numel()
        norm = torch.cat(weights).sum().clamp(min=1.0) if weights else cls.new_tensor(1.0)
        loss_cls = quality_focal_loss(cls, cls_target).sum() / norm
        zero = reg.sum() * 0.0
        loss_box = torch.cat(box_terms).sum() / norm if box_terms else zero
        loss_dfl = torch.cat(dfl_terms).sum() / norm if dfl_terms else zero
        parts = {"cls": self.w_cls * loss_cls, "box": self.w_box * loss_box, "dfl": self.w_dfl * loss_dfl}
        total = sum(parts.values())
        return total, {**{k: v.detach() for k, v in parts.items()}, "num_pos": num_pos}
