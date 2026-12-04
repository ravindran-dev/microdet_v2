import json
import random

import numpy as np
import pytest
from conftest import make_coco

from microdet.data import DetectionDataset, load_data_config, tools
from microdet.errors import ConfigError
from microdet.evaluation import coco_evaluate, threshold_metrics
from microdet.models.detector import IMAGENET_MEAN, IMAGENET_STD


def test_multiclass_category_mapping(dataset):
    config = load_data_config(dataset)
    assert config.names == ["square", "disc"] and config.category_ids == [3, 7]
    split = config.split("train")
    ds = DetectionDataset(split.images, split.annotations, (160, 160), IMAGENET_MEAN, IMAGENET_STD)
    labels = {int(v) for i in range(len(ds)) for v in ds[i][1]["labels"]}
    assert labels == {0, 1}


def test_augmented_boxes_stay_on_canvas_and_on_their_object(dataset):
    random.seed(0)
    np.random.seed(0)
    split = load_data_config(dataset).split("train")
    ds = DetectionDataset(split.images, split.annotations, (160, 192), (0, 0, 0), (1, 1, 1), augment=True, mosaic=0.5)
    checked = 0
    for i in range(40):
        image, target = ds[i % len(ds)]
        boxes = target["boxes"]
        assert image.shape == (3, 160, 192) and len(boxes) == len(target["labels"])
        if len(boxes):
            assert boxes[:, [0, 2]].min() >= 0 and boxes[:, [0, 2]].max() <= 192
            assert boxes[:, [1, 3]].min() >= 0 and boxes[:, [1, 3]].max() <= 160
            assert (boxes[:, 2:] > boxes[:, :2]).all()
        for (x1, y1, x2, y2), label in zip(boxes.tolist(), target["labels"].tolist()):
            if x2 - x1 < 12 or y2 - y1 < 12:
                continue
            centre = image[:, int((y1 + y2) / 2), int((x1 + x2) / 2)]
            # Another object may cover the centre, but it must be object-coloured, not background.
            assert centre.max() > 0.4, (label, centre)
            checked += 1
    assert checked > 20


def test_train_and_val_must_not_share_images(tmp_path):
    make_coco(tmp_path / "all")
    entry = "{images: all, annotations: all/annotations.json}"
    (tmp_path / "data.yaml").write_text(f"train: {entry}\nval: {entry}\n")
    with pytest.raises(ConfigError, match="leakage"):
        load_data_config(tmp_path / "data.yaml")


def test_split_is_deterministic_disjoint_and_keeps_duplicates_together(tmp_path):
    annotations = make_coco(tmp_path / "src", count=30)
    data = json.loads(annotations.read_text())
    copy = tmp_path / "src" / "copy.png"
    copy.write_bytes((tmp_path / "src" / data["images"][0]["file_name"]).read_bytes())
    data["images"].append({**data["images"][0], "id": 99, "file_name": "copy.png"})
    annotations.write_text(json.dumps(data))
    before = annotations.read_bytes()
    first = tools.split_coco(tmp_path / "src", annotations, tmp_path / "a", hamming=0)
    second = tools.split_coco(tmp_path / "src", annotations, tmp_path / "b", hamming=0)
    assert first["splits"] == second["splits"] and annotations.read_bytes() == before
    splits = [
        {i["file_name"] for i in json.loads((tmp_path / "a" / f"{n}.json").read_text())["images"]}
        for n in ("train", "val", "test")
    ]
    assert sum(map(len, splits)) == 31 == len(set().union(*splits))
    assert any({"copy.png", data["images"][0]["file_name"]} <= s for s in splits)


def test_validation_reports_problems(tmp_path):
    annotations = make_coco(tmp_path / "d")
    data = json.loads(annotations.read_text())
    data["annotations"][0]["bbox"] = [0, 0, -1, 5]
    (tmp_path / "d" / data["images"][1]["file_name"]).write_bytes(b"junk")
    (tmp_path / "d" / data["images"][2]["file_name"]).unlink()
    annotations.write_text(json.dumps(data))
    report = tools.validate_coco(tmp_path / "d", annotations)
    assert not report["ok"] and report["invalid_boxes"] and report["corrupt_images"] and report["missing_images"]


def test_yolo_and_voc_conversion(tmp_path):
    make_coco(tmp_path / "images", count=1, size=(100, 200))
    name = "img_0_0"
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / f"{name}.txt").write_text("1 0.5 0.5 0.1 0.2\n")
    tools.yolo_to_coco(tmp_path / "images", tmp_path / "labels", ["a", "b"], tmp_path / "yolo.json")
    ann = json.loads((tmp_path / "yolo.json").read_text())["annotations"][0]
    assert ann["bbox"] == pytest.approx([90, 40, 20, 20]) and ann["category_id"] == 2
    (tmp_path / "xml").mkdir()
    (tmp_path / "xml" / "a.xml").write_text(
        f"<annotation><filename>{name}.png</filename><size><width>200</width><height>100</height></size>"
        "<object><name>cat</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>20</ymax></bndbox>"
        "</object></annotation>"
    )
    tools.voc_to_coco(tmp_path / "images", tmp_path / "xml", tmp_path / "voc.json")
    assert json.loads((tmp_path / "voc.json").read_text())["annotations"][0]["bbox"] == [0, 0, 10, 20]


def ground_truth():
    return {
        "images": [{"id": 1, "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "a"}],
        "annotations": [
            {"id": 0, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]},
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [60, 60, 20, 20]},
        ],
    }


def test_coco_ap_is_not_precision_times_recall():
    hit = {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.9}
    miss = {"image_id": 1, "category_id": 1, "bbox": [40, 0, 5, 5], "score": 0.1}
    metrics = coco_evaluate(ground_truth(), [hit, miss], ["a"], [1])
    assert metrics["mAP50"] == pytest.approx(51 / 101, abs=1e-6)  # P*R would be 0.25
    assert metrics["AP_large"] is None  # undefined, not zero
    point = threshold_metrics(ground_truth(), [hit, miss], conf=0.05)
    assert (point["precision"], point["recall"]) == (0.5, 0.5)


def test_evaluation_without_detections():
    assert coco_evaluate(ground_truth(), [], ["a"], [1])["mAP50"] == 0
    assert threshold_metrics(ground_truth(), [])["precision"] is None
