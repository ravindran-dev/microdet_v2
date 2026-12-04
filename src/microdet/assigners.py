"""Label assignment. Both assigners return per-point (gt index or -1)."""

import torch

from . import ops


def _inside(points, boxes):
    d = ops.box2distance(points[:, None, :], boxes[None, :, :])
    return d.amin(-1) > 0


def _nearest_fallback(candidates, points, strides, boxes):
    """Give boxes that contain no point (tiny objects) their nearest stride-8 point."""
    empty = (~candidates.any(0)).nonzero().flatten()
    if empty.numel():
        centres = (boxes[empty, :2] + boxes[empty, 2:]) / 2
        dist = torch.cdist(centres, points)
        dist[:, strides != strides.min()] = float("inf")
        candidates[dist.argmin(1), empty] = True
    return candidates


class TaskAlignedAssigner:
    """TOOD-style assignment: top-k points by score^alpha * IoU^beta inside each box."""

    def __init__(self, topk=13, alpha=1.0, beta=6.0):
        self.topk, self.alpha, self.beta = topk, alpha, beta

    @torch.no_grad()
    def __call__(self, points, strides, scores, pred_boxes, gt_boxes, gt_labels):
        """Return (gt_index [P], quality [P])."""
        num_points, num_gt = points.shape[0], gt_boxes.shape[0]
        index = torch.full((num_points,), -1, dtype=torch.long, device=points.device)
        quality = points.new_zeros(num_points)
        if num_gt == 0:
            return index, quality
        candidates = _nearest_fallback(_inside(points, gt_boxes), points, strides, gt_boxes)
        iou = ops.box_iou(pred_boxes, gt_boxes)
        align = scores[:, gt_labels].clamp(min=1e-9) ** self.alpha * iou.clamp(min=1e-4) ** self.beta
        align = align * candidates
        top = align.topk(min(self.topk, num_points), dim=0).indices
        selected = torch.zeros_like(candidates)
        selected.scatter_(0, top, True)
        selected &= candidates
        # A point claimed by several boxes goes to the one it overlaps most.
        owner = torch.where(selected, iou, -1.0).argmax(1)
        positive = selected.any(1)
        index[positive] = owner[positive]
        final = torch.zeros_like(selected)
        final[positive, owner[positive]] = True
        # Normalise alignment per box so the best point's target equals that box's best IoU.
        align_final = align * final
        max_align = align_final.amax(0).clamp(min=1e-12)
        max_iou = (iou * final).amax(0).clamp(min=0.05)
        quality[positive] = (align_final / max_align * max_iou)[positive, owner[positive]].clamp(max=1.0)
        return index, quality


class CenterAssigner:
    """Legacy-style centre sampling: points inside the box and near its centre."""

    def __init__(self, radius=2.5):
        self.radius = radius

    @torch.no_grad()
    def __call__(self, points, strides, scores, pred_boxes, gt_boxes, gt_labels):
        num_points = points.shape[0]
        index = torch.full((num_points,), -1, dtype=torch.long, device=points.device)
        quality = points.new_zeros(num_points)
        if gt_boxes.shape[0] == 0:
            return index, quality
        centres = (gt_boxes[:, :2] + gt_boxes[:, 2:]) / 2
        dist = torch.cdist(points, centres)
        candidates = _inside(points, gt_boxes) & (dist <= self.radius * strides[:, None])
        candidates = _nearest_fallback(candidates, points, strides, gt_boxes)
        positive = candidates.any(1)
        owner = torch.where(candidates, dist, float("inf")).argmin(1)
        index[positive] = owner[positive]
        iou = ops.box_iou(pred_boxes, gt_boxes)
        quality[positive] = iou[positive, owner[positive]].clamp(0.05, 1.0)
        return index, quality


ASSIGNERS = {"tal": TaskAlignedAssigner, "center": CenterAssigner}
