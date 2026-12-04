"""Geometry shared by training, inference and export.

Coordinate conventions
----------------------
* Boxes are ``xyxy`` in continuous pixel coordinates: pixel ``i`` covers ``[i, i+1)``.
* The point for feature cell ``(i, j)`` at stride ``s`` is ``((i + .5) * s, (j + .5) * s)``.
* The head regresses ``ltrb`` distances in *stride units*; pixels = distance * stride.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms  # at module level so import cost is never timed


def make_points(shapes, strides, device=None):
    """Return (points [P, 2], stride per point [P]) for a list of (H, W) levels."""
    points, stride_list = [], []
    for (h, w), s in zip(shapes, strides):
        ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * s
        xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * s
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        points.append(torch.stack((gx, gy), -1).reshape(-1, 2))
        stride_list.append(torch.full((h * w,), float(s), device=device))
    return torch.cat(points), torch.cat(stride_list)


def dfl_expectation(reg: torch.Tensor) -> torch.Tensor:
    """Distribution logits [..., 4 * bins] -> expected distances [..., 4]. Differentiable."""
    bins = reg.shape[-1] // 4
    prob = reg.reshape(*reg.shape[:-1], 4, bins).softmax(-1)
    return (prob * torch.arange(bins, device=reg.device, dtype=prob.dtype)).sum(-1)


def distance2box(points, distances):
    return torch.cat((points - distances[..., :2], points + distances[..., 2:]), -1)


def box2distance(points, boxes):
    return torch.cat((points - boxes[..., :2], boxes[..., 2:] - points), -1)


def box_iou(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Pairwise IoU of [N, 4] and [M, 4]."""
    wh = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(0)
    inter = wh.prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp(0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp(0).prod(-1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + eps)


def letterbox(image: np.ndarray, size, pad_value: int = 114):
    """Resize keeping aspect ratio and centre-pad to ``size`` = (height, width)."""
    h, w = image.shape[:2]
    th, tw = size
    scale = min(th / h, tw / w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    if (nh, nw) != (h, w):
        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (th - nh) // 2, (tw - nw) // 2
    canvas = np.full((th, tw, 3), pad_value, dtype=np.uint8)
    canvas[top : top + nh, left : left + nw] = image
    # Per-axis scales: rounding makes them differ slightly from `scale`.
    meta = {"scale_x": nw / w, "scale_y": nh / h, "pad_x": left, "pad_y": top, "orig_h": h, "orig_w": w}
    return canvas, meta


def boxes_to_input(boxes, meta):
    out = boxes.copy()
    out[:, 0::2] = out[:, 0::2] * meta["scale_x"] + meta["pad_x"]
    out[:, 1::2] = out[:, 1::2] * meta["scale_y"] + meta["pad_y"]
    return out


def boxes_to_original(boxes: torch.Tensor, meta) -> torch.Tensor:
    out = boxes.clone()
    out[:, 0::2] = ((out[:, 0::2] - meta["pad_x"]) / meta["scale_x"]).clamp(0, meta["orig_w"])
    out[:, 1::2] = ((out[:, 1::2] - meta["pad_y"]) / meta["scale_y"]).clamp(0, meta["orig_h"])
    return out


def normalize(image_rgb: np.ndarray, mean, std) -> torch.Tensor:
    arr = (image_rgb.astype(np.float32) / 255.0 - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def postprocess(
    boxes, scores, *, conf=0.25, iou=0.45, max_det=300, classes=None, agnostic=False, min_box=0.0, max_nms=3000
):
    """NMS for one image. ``boxes`` [P, 4], ``scores`` [P, C] probabilities.

    ``conf`` may be a float or a per-class sequence. Returns [N, 6]: x1 y1 x2 y2 score class.
    """
    boxes, scores = boxes.float(), scores.float()
    thr = torch.as_tensor(conf, dtype=scores.dtype, device=scores.device)
    keep = scores > thr
    if classes is not None:
        allowed = torch.zeros(scores.shape[1], dtype=torch.bool, device=scores.device)
        allowed[list(classes)] = True
        keep &= allowed
    point, cls = keep.nonzero(as_tuple=True)
    score = scores[point, cls]
    box = boxes[point]
    wh = box[:, 2:] - box[:, :2]
    valid = (wh > 0).all(-1) & (wh >= min_box).all(-1) & torch.isfinite(box).all(-1)
    box, score, cls = box[valid], score[valid], cls[valid]
    if score.numel() > max_nms:
        score, order = score.topk(max_nms)
        box, cls = box[order], cls[order]
    kept = batched_nms(box, score, torch.zeros_like(cls) if agnostic else cls, iou)[:max_det]
    return torch.cat((box[kept], score[kept, None], cls[kept, None].to(box.dtype)), 1)
