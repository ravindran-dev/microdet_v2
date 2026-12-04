"""Dataset validation, duplicate detection, leakage-free splitting and conversion."""

import hashlib
import json
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from ..errors import ConfigError, MissingInputError
from .config import read_coco

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def difference_hash(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    small = cv2.resize(image, (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits(small[:, 1:] > small[:, :-1])


def validate_coco(images_dir, annotations) -> dict:
    """Report missing/corrupt images, invalid boxes, duplicates and class statistics."""
    coco = read_coco(annotations)
    images_dir = Path(images_dir)
    by_id = {i["id"]: i for i in coco["images"]}
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    report = defaultdict(list)
    digests = defaultdict(list)
    for img in coco["images"]:
        path = images_dir / img["file_name"]
        if not path.is_file():
            report["missing_images"].append(img["file_name"])
            continue
        decoded = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            report["corrupt_images"].append(img["file_name"])
            continue
        if decoded.shape[:2] != (img["height"], img["width"]):
            report["size_mismatch"].append(img["file_name"])
        digests[sha256(path)].append(img["file_name"])
    counts, sizes = Counter(), Counter()
    for ann in coco["annotations"]:
        img = by_id.get(ann["image_id"])
        x, y, w, h = ann["bbox"]
        if img is None or ann["category_id"] not in categories:
            report["orphan_annotations"].append(ann.get("id"))
            continue
        if w <= 0 or h <= 0 or x < -1 or y < -1 or x + w > img["width"] + 1 or y + h > img["height"] + 1:
            report["invalid_boxes"].append(ann.get("id"))
        counts[categories[ann["category_id"]]] += 1
        area = w * h
        sizes["small" if area < 32**2 else "medium" if area < 96**2 else "large"] += 1
    duplicates = [group for group in digests.values() if len(group) > 1]
    annotated = {a["image_id"] for a in coco["annotations"]}
    errors = ("missing_images", "corrupt_images", "orphan_annotations", "invalid_boxes")
    return {
        "images": len(coco["images"]),
        "annotations": len(coco["annotations"]),
        "negative_images": sum(i not in annotated for i in by_id),
        "class_counts": dict(counts),
        "box_sizes": dict(sizes),
        "exact_duplicate_groups": duplicates,
        **{k: report[k] for k in (*errors, "size_mismatch")},
        "ok": not any(report[k] for k in errors),
    }


def group_images(images_dir, file_names, hamming=10, group_regex=None):
    """Union images that are exact duplicates, near duplicates, or share a regex group key."""
    parent = list(range(len(file_names)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(a)] = find(b)

    first_by_key = {}
    hashes, indices = [], []
    for i, name in enumerate(file_names):
        path = Path(images_dir) / name
        if not path.is_file():
            raise MissingInputError(f"Image not found: {path}")
        keys = [("sha", sha256(path))]
        if group_regex:
            match = re.search(group_regex, name)
            if match:
                keys.append(("group", match.group(match.lastindex or 0)))
        for key in keys:
            union(i, first_by_key.setdefault(key, i))
        h = difference_hash(path)
        if h is not None:
            hashes.append(h)
            indices.append(i)
    if hashes:
        bits = np.unpackbits(np.stack(hashes), axis=1).astype(np.float32)
        ones = bits.sum(1)
        distance = ones[:, None] + ones[None, :] - 2 * bits @ bits.T
        for a, b in zip(*np.nonzero(np.triu(distance <= hamming, 1))):
            union(indices[a], indices[b])
    return [find(i) for i in range(len(file_names))]


def split_coco(images_dir, annotations, output_dir, ratios=(0.7, 0.15, 0.15), seed=42, hamming=10, group_regex=None):
    """Deterministic group-aware split. Writes new files; the source is never modified."""
    if len(ratios) != 3 or any(r < 0 for r in ratios) or abs(sum(ratios) - 1) > 1e-6:
        raise ConfigError("ratios must be three non-negative numbers summing to 1")
    coco = read_coco(annotations)
    images = sorted(coco["images"], key=lambda i: i["file_name"])
    groups = defaultdict(list)
    for img, root in zip(images, group_images(images_dir, [i["file_name"] for i in images], hamming, group_regex)):
        groups[root].append(img)
    ordered = sorted(groups.values(), key=lambda g: g[0]["file_name"])
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=len, reverse=True)  # place big groups first; ties stay shuffled
    names = ("train", "val", "test")
    targets = [r * len(images) for r in ratios]
    buckets = [[], [], []]
    rng = random.Random(seed + 1)
    for group in ordered:
        deficit = [max(t - len(b), 0) for t, b in zip(targets, buckets)]
        if len(group) > 1:
            pick = int(np.argmax([d / t if t else -1 for d, t in zip(deficit, targets)]))
        else:
            pick = rng.choices(range(3), weights=deficit if sum(deficit) else ratios)[0]
        buckets[pick].extend(group)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": seed,
        "ratios": list(ratios),
        "hamming": hamming,
        "group_regex": group_regex,
        "source_sha256": sha256(annotations),
        "groups": len(groups),
        "splits": {},
    }
    for name, members in zip(names, buckets):
        ids = {i["id"] for i in members}
        subset = {
            "images": sorted(members, key=lambda i: i["id"]),
            "annotations": [a for a in coco["annotations"] if a["image_id"] in ids],
            "categories": coco["categories"],
        }
        out = output_dir / f"{name}.json"
        out.write_text(json.dumps(subset), encoding="utf-8")
        manifest["splits"][name] = {
            "images": len(members),
            "annotations": len(subset["annotations"]),
            "sha256": sha256(out),
        }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def yolo_to_coco(images_dir, labels_dir, names, output):
    images_dir, labels_dir = Path(images_dir), Path(labels_dir)
    if not images_dir.is_dir():
        raise MissingInputError(f"Image directory not found: {images_dir}")
    images, annotations = [], []
    for path in sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES):
        decoded = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise MissingInputError(f"Cannot decode image: {path}")
        h, w = decoded.shape[:2]
        rel = path.relative_to(images_dir)
        images.append({"id": len(images) + 1, "file_name": rel.as_posix(), "width": w, "height": h})
        label = labels_dir / rel.with_suffix(".txt")
        if not label.is_file():
            continue
        for number, line in enumerate(label.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                cls, cx, cy, bw, bh = line.split()
                cls, cx, cy, bw, bh = int(cls), float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
                if not 0 <= cls < len(names):
                    raise ValueError("class out of range")
            except ValueError as exc:
                raise ConfigError(f"{label}:{number}: invalid YOLO line ({exc})") from exc
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": len(images),
                    "category_id": cls + 1,
                    "bbox": [cx - bw / 2, cy - bh / 2, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                }
            )
    return _write_coco(images, annotations, names, output)


def voc_to_coco(images_dir, xml_dir, output):
    xml_files = sorted(Path(xml_dir).glob("*.xml"))
    if not xml_files:
        raise MissingInputError(f"No Pascal VOC XML files in {xml_dir}")
    parsed = []
    for xml in xml_files:
        if b"<!DOCTYPE" in xml.read_bytes():
            raise ConfigError(f"{xml}: DOCTYPE declarations are not accepted")
        root = ET.parse(xml).getroot()
        parsed.append(root)
    names = sorted({o.findtext("name") for r in parsed for o in r.findall("object")})
    images, annotations = [], []
    for root in parsed:
        filename = root.findtext("filename")
        if not (Path(images_dir) / filename).is_file():
            raise MissingInputError(f"Image not found: {Path(images_dir) / filename}")
        images.append(
            {
                "id": len(images) + 1,
                "file_name": filename,
                "width": int(root.findtext("size/width")),
                "height": int(root.findtext("size/height")),
            }
        )
        for obj in root.findall("object"):
            x1, y1, x2, y2 = (float(obj.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax"))
            x1, y1 = x1 - 1, y1 - 1  # VOC is 1-based and inclusive
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": len(images),
                    "category_id": names.index(obj.findtext("name")) + 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": (x2 - x1) * (y2 - y1),
                    "iscrowd": 0,
                }
            )
    return _write_coco(images, annotations, names, output)


def _write_coco(images, annotations, names, output):
    data = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(names)],
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(data), encoding="utf-8")
    return {"images": len(images), "annotations": len(annotations), "classes": list(names)}
