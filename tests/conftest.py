import json

import cv2
import numpy as np
import pytest
import torch

from microdet import checkpoint
from microdet.models import build_model

torch.set_num_threads(2)


def make_coco(root, count=8, classes=("square", "disc"), size=(96, 128), seed=0):
    """Synthetic two-class dataset with non-contiguous category ids."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    category_ids = [3 + 4 * i for i in range(len(classes))]
    images, annotations = [], []
    for i in range(count):
        image = rng.integers(0, 80, (*size, 3), np.uint8)
        name = f"img_{seed}_{i}.png"
        for j in range(2):
            w, h = (int(v) for v in rng.integers(20, 40, 2))
            x, y = int(rng.integers(0, size[1] - w)), int(rng.integers(0, size[0] - h))
            cls = (i + j) % len(classes)
            image[y : y + h, x : x + w] = (255, 40, 40) if cls == 0 else (40, 255, 40)
            annotations.append(
                {
                    "id": len(annotations),
                    "image_id": i,
                    "category_id": category_ids[cls],
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
        cv2.imwrite(str(root / name), image)
        images.append({"id": i, "file_name": name, "width": size[1], "height": size[0]})
    data = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": c, "name": n} for c, n in zip(category_ids, classes)],
    }
    path = root / "annotations.json"
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def dataset(tmp_path):
    make_coco(tmp_path / "train", seed=1)
    make_coco(tmp_path / "val", count=4, seed=2)
    config = tmp_path / "data.yaml"
    config.write_text(
        "train: {images: train, annotations: train/annotations.json}\n"
        "val: {images: val, annotations: val/annotations.json}\n"
    )
    return config


@pytest.fixture(scope="session")
def weights(tmp_path_factory):
    """An untrained two-class model saved with a small input size."""
    torch.manual_seed(0)
    model = build_model("microdet-n", num_classes=2, input_size=(160, 160))
    path = tmp_path_factory.mktemp("weights") / "tiny.pt"
    checkpoint.atomic_save(checkpoint.pack(model, ["square", "disc"]), path)
    return path


@pytest.fixture
def image_file(tmp_path):
    path = tmp_path / "inputs" / "ünïcode image.png"
    path.parent.mkdir()
    ok, data = cv2.imencode(".png", np.full((90, 120, 3), 100, np.uint8))
    data.tofile(path)
    return path
