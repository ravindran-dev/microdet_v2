"""Structured prediction results. Boxes are xyxy in original-image pixels."""

from __future__ import annotations

import colorsys
import csv
import io
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
import torch

from .errors import MicroDetError

SCHEMA_VERSION = 1
CSV_COLUMNS = ("source", "frame", "class_id", "class_name", "score", "x1", "y1", "x2", "y2")


def class_color(class_id: int):
    """Stable BGR colour per class."""
    r, g, b = colorsys.hsv_to_rgb((0.47 + class_id * 0.618034) % 1.0, 0.75, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


@dataclass
class Results:
    orig_img: np.ndarray  # BGR
    boxes: torch.Tensor  # [N, 4]
    scores: torch.Tensor  # [N]
    class_ids: torch.Tensor  # [N]
    names: list
    timing_ms: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    source: str = ""
    frame: int | None = None
    timestamp_ms: float | None = None
    warnings: list = field(default_factory=list)

    def __len__(self):
        return len(self.scores)

    @property
    def orig_shape(self):
        return self.orig_img.shape[:2]

    @property
    def class_names(self):
        return [self.names[i] for i in self.class_ids.tolist()]

    def cpu(self) -> Results:
        return replace(self, boxes=self.boxes.cpu(), scores=self.scores.cpu(), class_ids=self.class_ids.cpu())

    def numpy(self) -> dict:
        r = self.cpu()
        return {"boxes": r.boxes.numpy(), "scores": r.scores.numpy(), "class_ids": r.class_ids.numpy()}

    def detections(self) -> list:
        return [
            {
                "class_id": c,
                "class_name": self.names[c],
                "score": round(s, 6),
                "xyxy_original_pixels": [round(v, 2) for v in box],
            }
            for box, s, c in zip(self.boxes.tolist(), self.scores.tolist(), self.class_ids.tolist())
        ]

    def to_dict(self) -> dict:
        out = {
            "schema_version": SCHEMA_VERSION,
            **self.meta,
            "source": self.source,
            "original_shape": list(self.orig_shape),
            "detections": self.detections(),
            "timing_ms": {k: round(v, 3) for k, v in self.timing_ms.items()},
            "warnings": list(self.warnings),
        }
        if self.frame is not None:
            out.update(frame=self.frame, timestamp_ms=self.timestamp_ms)
        return out

    def to_json(self, path=None, indent=2) -> str:
        text = json.dumps(self.to_dict(), indent=indent)
        if path:
            _prepare(path).write_text(text + "\n", encoding="utf-8")
        return text

    def csv_rows(self):
        for d in self.detections():
            yield [
                self.source,
                "" if self.frame is None else self.frame,
                d["class_id"],
                d["class_name"],
                d["score"],
                *d["xyxy_original_pixels"],
            ]

    def to_csv(self, path=None) -> str:
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(self.csv_rows())
        if path:
            _prepare(path).write_text(buffer.getvalue(), encoding="utf-8", newline="")
        return buffer.getvalue()

    def to_coco(self, image_id=1, category_ids=None) -> list:
        ids = category_ids or list(range(1, len(self.names) + 1))
        return [
            {"image_id": image_id, "category_id": ids[c], "score": s, "bbox": [x1, y1, x2 - x1, y2 - y1]}
            for (x1, y1, x2, y2), s, c in zip(self.boxes.tolist(), self.scores.tolist(), self.class_ids.tolist())
        ]

    def plot(self, boxes=True, labels=True, thickness=None) -> np.ndarray:
        """Annotated BGR copy of the original image."""
        image = self.orig_img.copy()
        h, w = image.shape[:2]
        thickness = thickness or max(1, round(max(h, w) / 600))
        scale = max(0.35, max(h, w) / 1600)
        for box, score, c in zip(self.boxes.tolist(), self.scores.tolist(), self.class_ids.tolist()):
            x1, y1, x2, y2 = (round(v) for v in box)
            color = class_color(c)
            if boxes:
                cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
            if labels:
                text = f"{self.names[c]} {score:.2f}"
                (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
                x = max(0, min(x1, w - tw - 2))
                y = y1 - th - base - 2
                if y < 0:
                    y = min(y1 + 1, max(0, h - th - base - 2))
                cv2.rectangle(image, (x, y), (x + tw + 2, y + th + base + 2), color, -1)
                cv2.putText(
                    image, text, (x + 1, y + th + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA
                )
        return image

    def save(self, path) -> Path:
        path = _prepare(path)
        ok, data = cv2.imencode(path.suffix or ".png", self.plot())
        if not ok:
            raise MicroDetError(f"Cannot encode image as {path.suffix}")
        data.tofile(path)
        return path

    def show(self):
        from PIL import Image

        Image.fromarray(self.plot()[:, :, ::-1]).show()


def _prepare(path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
