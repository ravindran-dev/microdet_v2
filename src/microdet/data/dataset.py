"""COCO-format detection dataset with box-safe augmentation."""

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .. import ops
from ..errors import MissingInputError
from .config import categories_of, read_coco


def read_image(path) -> np.ndarray:
    """RGB image; works with non-ASCII paths on every platform."""
    path = Path(path)
    if not path.is_file():
        raise MissingInputError(f"Image not found: {path}")
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise MissingInputError(f"Cannot decode image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def clip_boxes(boxes, labels, width, height, before=None, min_side=1.0, min_visible=0.1):
    """Clip to the canvas and drop boxes that became degenerate or mostly invisible."""
    if len(boxes) == 0:
        return boxes, labels
    original = boxes if before is None else before
    area_before = np.clip(original[:, 2:] - original[:, :2], 0, None).prod(1)
    out = boxes.copy()
    out[:, 0::2] = out[:, 0::2].clip(0, width)
    out[:, 1::2] = out[:, 1::2].clip(0, height)
    wh = out[:, 2:] - out[:, :2]
    keep = (wh >= min_side).all(1) & (wh.prod(1) >= min_visible * np.maximum(area_before, 1e-6))
    return out[keep], labels[keep]


def random_affine(image, boxes, labels, size, scale=(0.5, 1.5), translate=0.2, fill=114):
    """Random scale and shift of ``image`` onto a ``size`` = (h, w) canvas."""
    th, tw = size
    h, w = image.shape[:2]
    s = random.uniform(*scale)
    tx = (tw - w * s) / 2 + random.uniform(-translate, translate) * tw
    ty = (th - h * s) / 2 + random.uniform(-translate, translate) * th
    matrix = np.array([[s, 0, tx], [0, s, ty]], np.float32)
    out = cv2.warpAffine(image, matrix, (tw, th), borderValue=(fill, fill, fill))
    moved = boxes * s + np.array([tx, ty, tx, ty], np.float32)
    return (out, *clip_boxes(moved, labels, tw, th, before=moved))


def hsv_jitter(image, h=0.015, s=0.5, v=0.35):
    gains = np.random.uniform(-1, 1, 3) * (h, s, v) + 1
    hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    x = np.arange(256, dtype=np.float32)
    luts = (((x * gains[0]) % 180), np.clip(x * gains[1], 0, 255), np.clip(x * gains[2], 0, 255))
    merged = cv2.merge([cv2.LUT(c, lut.astype(np.uint8)) for c, lut in zip((hue, sat, val), luts)])
    return cv2.cvtColor(merged, cv2.COLOR_HSV2RGB)


class DetectionDataset(Dataset):
    def __init__(self, images_dir, annotations, size, mean, std, augment=False, mosaic=0.0, category_ids=None):
        self.images_dir = Path(images_dir)
        self.size = tuple(size)
        self.mean, self.std = mean, std
        self.augment = augment
        self.mosaic = mosaic if augment else 0.0
        coco = read_coco(annotations)
        ids, self.names = categories_of(coco)
        self.category_ids = list(category_ids or ids)
        index_of = {cid: i for i, cid in enumerate(self.category_ids)}
        by_image = {}
        for ann in coco["annotations"]:
            if ann.get("iscrowd"):
                continue
            if ann["category_id"] not in index_of:
                raise ValueError(f"Annotation {ann.get('id')} uses unknown category {ann['category_id']}")
            x, y, w, h = ann["bbox"]
            if w > 0 and h > 0:
                by_image.setdefault(ann["image_id"], []).append((x, y, x + w, y + h, index_of[ann["category_id"]]))
        self.samples = [
            (img["id"], img["file_name"], np.array(by_image.get(img["id"], []), np.float32).reshape(-1, 5))
            for img in coco["images"]
        ]

    def __len__(self):
        return len(self.samples)

    def _load(self, i):
        image_id, file_name, ann = self.samples[i]
        return image_id, read_image(self.images_dir / file_name), ann[:, :4].copy(), ann[:, 4].astype(np.int64)

    def _resized(self, i):
        """Image scaled so its long side matches the network input."""
        _, image, boxes, labels = self._load(i)
        h, w = image.shape[:2]
        r = min(self.size[0] / h, self.size[1] / w)
        nw, nh = max(1, round(w * r)), max(1, round(h * r))
        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        boxes *= np.array([nw / w, nh / h, nw / w, nh / h], np.float32)
        return image, boxes, labels

    def _mosaic(self, i):
        th, tw = self.size
        canvas = np.full((th * 2, tw * 2, 3), 114, np.uint8)
        cx = int(random.uniform(0.5, 1.5) * tw)
        cy = int(random.uniform(0.5, 1.5) * th)
        all_boxes, all_labels = [], []
        for slot, j in enumerate([i] + [random.randrange(len(self)) for _ in range(3)]):
            image, boxes, labels = self._resized(j)
            h, w = image.shape[:2]
            x0 = cx - w if slot in (0, 2) else cx
            y0 = cy - h if slot in (0, 1) else cy
            xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, tw * 2), min(y0 + h, th * 2)
            canvas[ya:yb, xa:xb] = image[ya - y0 : yb - y0, xa - x0 : xb - x0]
            moved = boxes + np.array([x0, y0, x0, y0], np.float32)
            moved, labels = clip_boxes(moved, labels, tw * 2, th * 2, before=moved)
            all_boxes.append(moved)
            all_labels.append(labels)
        return canvas, np.concatenate(all_boxes), np.concatenate(all_labels)

    def __getitem__(self, i):
        image_id = self.samples[i][0]
        if self.augment:
            if random.random() < self.mosaic:
                image, boxes, labels = self._mosaic(i)
            else:
                image, boxes, labels = self._resized(i)
            image, boxes, labels = random_affine(image, boxes, labels, self.size)
            image = hsv_jitter(image)
            if random.random() < 0.5:
                image = image[:, ::-1]
                boxes = boxes[:, [2, 1, 0, 3]] * (-1, 1, -1, 1) + (self.size[1], 0, self.size[1], 0)
            meta = None
        else:
            _, image, boxes, labels = self._load(i)
            image, meta = ops.letterbox(image, self.size)
            boxes = ops.boxes_to_input(boxes, meta)
        target = {
            "boxes": torch.from_numpy(np.ascontiguousarray(boxes, np.float32)),
            "labels": torch.from_numpy(np.ascontiguousarray(labels)),
            "image_id": image_id,
            "meta": meta,
        }
        return ops.normalize(np.ascontiguousarray(image), self.mean, self.std), target


def collate(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)
