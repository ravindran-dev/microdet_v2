import torch
from torch.utils.data import DataLoader

from .. import ops
from ..data import DetectionDataset, collate
from ..data.config import read_coco
from ..evaluation import coco_evaluate, threshold_metrics


@torch.inference_mode()
def validate(
    model, data, split="val", *, batch=8, workers=4, conf=0.001, iou=0.6, max_det=100, report_conf=0.25, imgsz=None
):
    """Run COCO evaluation in original-image coordinates."""
    entry = data.split(split)
    cfg = model.cfg
    size = tuple(imgsz) if imgsz else cfg.input_size
    dataset = DetectionDataset(entry.images, entry.annotations, size, cfg.mean, cfg.std, category_ids=data.category_ids)
    loader = DataLoader(dataset, batch_size=batch, num_workers=workers, collate_fn=collate)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    detections = []
    for images, targets in loader:
        boxes, scores = model.decode(*model(images.to(device)))
        for b, target in enumerate(targets):
            out = ops.postprocess(boxes[b], scores[b], conf=conf, iou=iou, max_det=max_det).cpu()
            xyxy = ops.boxes_to_original(out[:, :4], target["meta"])
            for (x1, y1, x2, y2), score, cls in zip(xyxy.tolist(), out[:, 4].tolist(), out[:, 5].long().tolist()):
                detections.append(
                    {
                        "image_id": target["image_id"],
                        "category_id": data.category_ids[cls],
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": score,
                    }
                )
    model.train(was_training)
    ground_truth = read_coco(entry.annotations)
    metrics = coco_evaluate(ground_truth, detections, data.names, data.category_ids)
    metrics["at_threshold"] = threshold_metrics(ground_truth, detections, conf=report_conf)
    metrics.update(split=split, images=len(dataset), input_size=list(size), nms_iou=iou, max_det=max_det)
    return metrics
