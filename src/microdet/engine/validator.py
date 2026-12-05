import torch
from torch.utils.data import DataLoader

from .. import ops
from ..data import DetectionDataset, collate
from ..data.config import read_coco
from ..evaluation import coco_evaluate, error_analysis, threshold_metrics


@torch.inference_mode()
def validate(
    model, data, split="val", *, batch=8, workers=4, conf=0.001, iou=0.6, max_det=100, report_conf=0.25, imgsz=None
):
    """Run COCO evaluation in original-image coordinates.

    ``model`` is a MicroDet nn.Module or an inference backend (e.g. OnnxBackend) that maps a batch
    to (boxes, probabilities); the backend form evaluates exported models with the same code.
    """
    entry = data.split(split)
    cfg = model.cfg
    is_module = isinstance(model, torch.nn.Module)
    if not is_module and imgsz and tuple(imgsz) != tuple(model.input_size):
        raise ValueError("an exported model has a fixed input size")
    size = tuple(imgsz) if imgsz else tuple(model.input_size if not is_module else cfg.input_size)
    dataset = DetectionDataset(entry.images, entry.annotations, size, cfg.mean, cfg.std, category_ids=data.category_ids)
    loader = DataLoader(dataset, batch_size=batch, num_workers=workers, collate_fn=collate)
    if is_module:
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()

        def forward(images):
            return model.decode(*model(images.to(device)))
    else:
        forward = model
    detections = []
    for images, targets in loader:
        boxes, scores = forward(images)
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
    if is_module:
        model.train(was_training)
    ground_truth = read_coco(entry.annotations)
    metrics = coco_evaluate(ground_truth, detections, data.names, data.category_ids)
    metrics["at_threshold"] = threshold_metrics(ground_truth, detections, conf=report_conf)
    metrics["errors"] = error_analysis(ground_truth, detections, data.names, data.category_ids, conf=report_conf)
    metrics.update(split=split, images=len(dataset), input_size=list(size), nms_iou=iou, max_det=max_det)
    return metrics
