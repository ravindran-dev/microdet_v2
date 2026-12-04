"""Dataset description files (YAML or TOML).

path: ../..                  # optional root, relative to this file
train: {images: data, annotations: splits/train.json}
val:   {images: data, annotations: splits/val.json}
test:  {images: data, annotations: splits/test.json}
names: [person]              # optional; must match the annotation categories
"""

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..errors import ConfigError, MissingInputError

SPLITS = ("train", "val", "test")


def read_mapping(path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise MissingInputError(f"Config file not found: {path}")
    try:
        if path.suffix == ".toml":
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        else:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot parse {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping")
    return data


def read_coco(path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise MissingInputError(f"Annotation file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {path}: {exc}") from exc
    missing = [k for k in ("images", "annotations", "categories") if k not in data]
    if missing:
        raise ConfigError(f"{path} is not COCO format; missing {', '.join(missing)}")
    return data


@dataclass
class Split:
    images: Path
    annotations: Path


@dataclass
class DataConfig:
    splits: dict
    names: list
    category_ids: list  # contiguous class index -> COCO category id

    def split(self, name) -> Split:
        if name not in self.splits:
            raise ConfigError(f"Dataset has no '{name}' split")
        return self.splits[name]


def categories_of(coco: dict):
    cats = sorted(coco["categories"], key=lambda c: c["id"])
    return [c["id"] for c in cats], [c["name"] for c in cats]


def load_data_config(path) -> DataConfig:
    path = Path(path)
    raw = read_mapping(path)
    root = (path.parent / raw.get("path", ".")).resolve()
    splits = {}
    for name in SPLITS:
        if name not in raw:
            continue
        entry = raw[name]
        if not isinstance(entry, dict) or not {"images", "annotations"} <= set(entry):
            raise ConfigError(f"{path}: '{name}' needs 'images' and 'annotations'")
        splits[name] = Split(root / entry["images"], root / entry["annotations"])
    if "train" not in splits or "val" not in splits:
        raise ConfigError(f"{path} must define separate 'train' and 'val' splits")

    category_ids = names = None
    seen = {}
    for name, split in splits.items():
        coco = read_coco(split.annotations)
        ids, split_names = categories_of(coco)
        if category_ids is None:
            category_ids, names = ids, split_names
        elif (ids, split_names) != (category_ids, names):
            raise ConfigError(f"Category definitions differ between splits (see '{name}')")
        for image in coco["images"]:
            key = (split.images / image["file_name"]).resolve()
            if key in seen and seen[key] != name:
                raise ConfigError(f"Data leakage: {key.name} appears in both '{seen[key]}' and '{name}'")
            seen[key] = name
    if "names" in raw:
        if len(raw["names"]) != len(category_ids):
            raise ConfigError(f"{path}: {len(raw['names'])} names but {len(category_ids)} annotation categories")
        names = [str(n) for n in raw["names"]]
    return DataConfig(splits, names, category_ids)
