"""COCO evaluation (pycocotools) plus clearly separate threshold-based metrics."""

import contextlib
import io

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

STAT_NAMES = (
    "mAP50_95",
    "mAP50",
    "AP75",
    "AP_small",
    "AP_medium",
    "AP_large",
    "AR1",
    "AR10",
    "AR100",
    "AR_small",
    "AR_medium",
    "AR_large",
)


def _mean_valid(values):
    values = values[values > -1]
    return float(values.mean()) if values.size else None


def coco_evaluate(ground_truth: dict, detections: list, names, category_ids) -> dict:
    """``ground_truth`` is a COCO dict; ``detections`` are COCO result records.

    AP values are ``None`` where undefined (e.g. no large objects), never zero.
    """
    gt = {
        "images": ground_truth["images"],
        "categories": ground_truth["categories"],
        "annotations": [
            {**a, "id": n, "area": a.get("area", a["bbox"][2] * a["bbox"][3]), "iscrowd": a.get("iscrowd", 0)}
            for n, a in enumerate(ground_truth["annotations"], 1)  # pycocotools mishandles id 0
        ],
        "info": {},
    }
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        if detections:
            coco_dt = coco_gt.loadRes([dict(d) for d in detections])
        else:
            coco_dt = COCO()
            coco_dt.dataset = {**gt, "annotations": []}
            coco_dt.createIndex()
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    metrics = {k: (None if v < 0 else float(v)) for k, v in zip(STAT_NAMES, evaluator.stats)}
    precision = evaluator.eval["precision"]  # [iou, recall, category, area, max_det]
    ordered = list(evaluator.params.catIds)
    metrics["per_class"] = {}
    metrics["pr_curve_iou50"] = {}
    for name, cid in zip(names, category_ids):
        k = ordered.index(cid)
        metrics["per_class"][name] = {
            "AP50_95": _mean_valid(precision[:, :, k, 0, -1]),
            "AP50": _mean_valid(precision[0, :, k, 0, -1]),
        }
        curve = precision[0, :, k, 0, -1]
        metrics["pr_curve_iou50"][name] = [None if v < 0 else round(float(v), 5) for v in curve]
    return metrics


def threshold_metrics(ground_truth: dict, detections: list, conf=0.25, iou=0.5) -> dict:
    """Precision / recall / F1 at one operating point. These are *not* average precision."""
    truths, found = {}, {}
    for a in ground_truth["annotations"]:
        if not a.get("iscrowd"):
            truths.setdefault((a["image_id"], a["category_id"]), []).append(a["bbox"])
    for d in detections:
        if d["score"] >= conf:
            found.setdefault((d["image_id"], d["category_id"]), []).append(d)
    tp = fp = 0
    for key, dets in found.items():
        boxes = np.array(truths.get(key, []), np.float64).reshape(-1, 4)
        used = np.zeros(len(boxes), bool)
        for d in sorted(dets, key=lambda d: -d["score"]):
            if len(boxes):
                x, y, w, h = d["bbox"]
                iw = np.clip(np.minimum(boxes[:, 0] + boxes[:, 2], x + w) - np.maximum(boxes[:, 0], x), 0, None)
                ih = np.clip(np.minimum(boxes[:, 1] + boxes[:, 3], y + h) - np.maximum(boxes[:, 1], y), 0, None)
                inter = iw * ih
                overlap = inter / np.maximum(boxes[:, 2] * boxes[:, 3] + w * h - inter, 1e-9)
                overlap[used] = -1
                best = int(overlap.argmax())
                if overlap[best] >= iou:
                    used[best] = True
                    tp += 1
                    continue
            fp += 1
    total = sum(len(v) for v in truths.values())
    fn = total - tp
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / total if total else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"conf": conf, "iou": iou, "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}
