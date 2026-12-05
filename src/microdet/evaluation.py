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


def _iou_xywh(box, boxes):
    if not len(boxes):
        return np.zeros(0)
    x, y, w, h = box
    iw = np.clip(np.minimum(boxes[:, 0] + boxes[:, 2], x + w) - np.maximum(boxes[:, 0], x), 0, None)
    ih = np.clip(np.minimum(boxes[:, 1] + boxes[:, 3], y + h) - np.maximum(boxes[:, 1], y), 0, None)
    inter = iw * ih
    return inter / np.maximum(boxes[:, 2] * boxes[:, 3] + w * h - inter, 1e-9)


def _greedy_tp(truth, dets, iou):
    """Per-class greedy matching by descending score; returns a TP flag per detection (input order)."""
    flags = np.zeros(len(dets), bool)
    for cid in {d["category_id"] for d in dets}:
        boxes = np.array([t["bbox"] for t in truth if t["category_id"] == cid], np.float64).reshape(-1, 4)
        used = np.zeros(len(boxes), bool)
        for i in sorted((i for i, d in enumerate(dets) if d["category_id"] == cid), key=lambda i: -dets[i]["score"]):
            overlap = _iou_xywh(dets[i]["bbox"], boxes)
            if overlap.size:
                overlap[used] = -1
                best = int(overlap.argmax())
                if overlap[best] >= iou:
                    used[best] = flags[i] = True
    return flags


def error_analysis(ground_truth: dict, detections: list, names, category_ids, conf=0.25, iou=0.5, bins=10, worst=10):
    """Where the errors come from, at one operating point (``conf``, ``iou``).

    - confusion matrix: rows are ground-truth classes, columns predicted classes; the extra
      "background" row holds unmatched detections and the extra column missed objects.
    - false positives (detections >= conf that match nothing) by cause: duplicate, localization
      (right class, 0.1 <= IoU < iou), classification (wrong class, IoU >= iou), both, background.
    - false negatives (missed objects) by cause: low_confidence (a right-class match exists below conf),
      localization, classification, missed (nothing overlaps).
    - calibration: precision of all detections per score bin and the expected calibration error.
      For a detector this measures "how often a box with score s is correct", not a class probability.
    """
    index = {cid: k for k, cid in enumerate(category_ids)}
    n = len(category_ids)
    matrix = np.zeros((n + 1, n + 1), int)
    fp = dict.fromkeys(("background", "localization", "duplicate", "classification", "both"), 0)
    fn = dict.fromkeys(("missed", "low_confidence", "localization", "classification"), 0)
    files = {im["id"]: im.get("file_name", str(im["id"])) for im in ground_truth["images"]}
    truths, preds = {}, {}
    for a in ground_truth["annotations"]:
        if not a.get("iscrowd") and a["category_id"] in index:
            truths.setdefault(a["image_id"], []).append(a)
    for d in detections:
        preds.setdefault(d["image_id"], []).append(d)
    per_image = {}
    scores, correct = [], []
    for image_id in files:
        truth, dets = truths.get(image_id, []), preds.get(image_id, [])
        flags = _greedy_tp(truth, dets, iou)  # calibration uses every detection, at every score
        scores += [d["score"] for d in dets]
        correct += flags.tolist()
        boxes = np.array([t["bbox"] for t in truth], np.float64).reshape(-1, 4)
        gt_cls = np.array([index[t["category_id"]] for t in truth], int)
        kept = sorted((d for d in dets if d["score"] >= conf), key=lambda d: -d["score"])
        taken = np.zeros(len(truth), bool)
        leftover = []
        for d in kept:  # pass 1: correct class, best free match
            overlap = _iou_xywh(d["bbox"], boxes)
            same = overlap * (gt_cls == index[d["category_id"]]) - taken * 2
            best = int(same.argmax()) if len(truth) else -1
            if best >= 0 and same[best] >= iou:
                taken[best] = True
                matrix[gt_cls[best], gt_cls[best]] += 1
            else:
                leftover.append((d, overlap))
        errors = 0
        for d, overlap in leftover:  # pass 2: explain each false positive
            p = index[d["category_id"]]
            same, other = gt_cls == p, gt_cls != p
            best_same = overlap[same].max(initial=0.0)
            free_other = overlap * other * ~taken
            errors += 1
            if best_same >= iou:
                fp["duplicate"] += 1
                matrix[n, p] += 1
            elif free_other.size and free_other.max() >= iou:
                k = int(free_other.argmax())
                taken[k] = True
                matrix[gt_cls[k], p] += 1
                fp["classification"] += 1
            elif best_same >= 0.1:
                fp["localization"] += 1
                matrix[n, p] += 1
            elif overlap.max(initial=0.0) >= 0.1:
                fp["both"] += 1
                matrix[n, p] += 1
            else:
                fp["background"] += 1
                matrix[n, p] += 1
        for k, t in enumerate(truth):  # explain each missed object
            if taken[k]:
                continue
            matrix[gt_cls[k], n] += 1
            errors += 1
            cand = [(d, _iou_xywh(t["bbox"], np.array([d["bbox"]], np.float64))[0]) for d in dets]
            right = [(d, o) for d, o in cand if index[d["category_id"]] == gt_cls[k]]
            if any(o >= iou and d["score"] < conf for d, o in right):
                fn["low_confidence"] += 1
            elif any(o >= 0.1 and d["score"] >= conf for d, o in right):
                fn["localization"] += 1
            elif any(o >= iou and d["score"] >= conf for d, o in cand):
                fn["classification"] += 1
            else:
                fn["missed"] += 1
        per_image[image_id] = errors
    # Matched objects whose class was confused were counted in the matrix row, not as missed;
    # they are false negatives for their true class all the same.
    edges = np.linspace(0, 1, bins + 1)
    scores_a, correct_a = np.array(scores), np.array(correct, bool)
    table, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (scores_a >= lo) & ((scores_a < hi) if hi < 1 else (scores_a <= hi))
        count = int(inside.sum())
        if count:
            mean_score, precision = float(scores_a[inside].mean()), float(correct_a[inside].mean())
            ece += count / len(scores_a) * abs(precision - mean_score)
        table.append(
            {
                "range": [round(float(lo), 2), round(float(hi), 2)],
                "count": count,
                "mean_score": round(mean_score, 4) if count else None,
                "precision": round(precision, 4) if count else None,
            }
        )
    above = scores_a >= conf
    ece_above = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = above & (scores_a >= lo) & ((scores_a < hi) if hi < 1 else (scores_a <= hi))
        if inside.any():
            ece_above += inside.sum() / above.sum() * abs(correct_a[inside].mean() - scores_a[inside].mean())
    labels = [*names, "background"]
    ranked = sorted(per_image.items(), key=lambda kv: (-kv[1], files[kv[0]]))[:worst]
    return {
        "conf": conf,
        "iou": iou,
        "confusion_matrix": {
            "labels": labels,
            "rows": "ground truth",
            "columns": "prediction",
            "matrix": matrix.tolist(),
        },
        "false_positives": fp,
        "false_negatives": fn,
        "calibration": {
            "bins": table,
            "expected_calibration_error": round(ece, 4) if scores else None,
            "detections": len(scores),
            "expected_calibration_error_above_conf": round(float(ece_above), 4) if above.any() else None,
            "detections_above_conf": int(above.sum()),
            "match_iou": iou,
            "meaning": "precision of detections in each score bin (IoU >= match_iou, per-class greedy)",
        },
        "worst_images": [{"file": files[i], "errors": e} for i, e in ranked if e],
    }
