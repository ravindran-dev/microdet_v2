"""Single-device training with AMP, EMA, warmup/cosine schedule and AP-based checkpoints."""

from __future__ import annotations

import copy
import csv
import json
import math
import platform
import random
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from .. import __version__, checkpoint
from ..data import DetectionDataset, collate, load_data_config
from ..data.tools import sha256
from ..errors import ConfigError, MicroDetError
from ..losses import DetectionLoss
from ..models import build_model
from ..models.backbone import load_imagenet_weights
from ..utils import select_device
from .validator import validate


@dataclass
class TrainConfig:
    data: str = ""
    model: str = "microdet-n"
    epochs: int = 100
    imgsz: int = 640
    batch: int = 16
    workers: int = 4
    device: str = "auto"
    output: str = "runs/train"
    seed: int = 42
    optimizer: str = "adamw"
    lr: float = 0.002
    final_lr_fraction: float = 0.02
    weight_decay: float = 0.05
    warmup_epochs: float = 2.0
    accumulate: int = 1
    clip_grad: float = 10.0
    ema_decay: float = 0.9998
    amp: bool = True
    pretrained: bool = True  # ImageNet backbone weights (downloads once)
    weights: str = ""  # fine-tune from a MicroDet checkpoint
    resume: str = ""  # continue an interrupted run; never automatic
    freeze_backbone: int = 0
    assigner: str = "tal"
    iou_loss: str = "giou"
    mosaic: float = 0.5
    close_mosaic: int = 10
    val_interval: int = 5
    patience: int = 0  # validations without improvement before stopping; 0 disables

    @classmethod
    def from_dict(cls, values: dict) -> TrainConfig:
        types = {f.name: type(f.default) for f in fields(cls)}
        unknown = sorted(set(values) - set(types))
        if unknown:
            raise ConfigError(f"Unknown training options: {', '.join(unknown)}")
        out = {}
        for key, value in values.items():
            kind = types[key]
            try:
                if kind is bool and isinstance(value, str):
                    value = {"true": True, "1": True, "false": False, "0": False}[value.lower()]
                out[key] = kind(value)
            except (ValueError, KeyError):
                raise ConfigError(f"Invalid value for {key}: {value!r}") from None
        cfg = cls(**out)
        if not cfg.data:
            raise ConfigError("Training needs data=<dataset.yaml>")
        if min(cfg.epochs, cfg.batch, cfg.accumulate, cfg.val_interval) < 1:
            raise ConfigError("epochs, batch, accumulate and val_interval must be positive")
        return cfg


class ModelEMA:
    def __init__(self, model, decay):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay, self.updates = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / 500))
        source = model.state_dict()
        for key, value in self.model.state_dict().items():
            if value.is_floating_point():
                value.lerp_(source[key], 1 - d)
            else:
                value.copy_(source[key])


def build_optimizer(model, cfg):
    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.ndim > 1 else no_decay).append(p)  # norms and biases are 1-D
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.lr)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(groups, lr=cfg.lr, momentum=0.937, nesterov=True)
    raise ConfigError("optimizer must be adamw or sgd")


def lr_at(step, total, warmup, cfg):
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    floor = cfg.final_lr_fraction
    return cfg.lr * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(0)  # one thread per loader worker; avoids CPU oversubscription


def train(config: dict | TrainConfig, log=print) -> dict:
    cfg = config if isinstance(config, TrainConfig) else TrainConfig.from_dict(config)
    device = select_device(cfg.device)
    data = load_data_config(cfg.data)
    seed_everything(cfg.seed)
    out = Path(cfg.output)
    weights_dir = out / "weights"
    if not cfg.resume and (weights_dir / "last.ckpt").exists():
        raise ConfigError(f"{out} already holds a run; pass resume={weights_dir / 'last.ckpt'} or another output=")
    weights_dir.mkdir(parents=True, exist_ok=True)

    resume = checkpoint.read(cfg.resume) if cfg.resume else None
    size = (cfg.imgsz, cfg.imgsz)
    if cfg.weights:
        source, source_names, _ = checkpoint.load_model(cfg.weights)
        if source.cfg.distance_units != "stride":
            raise ConfigError("Legacy checkpoints cannot be fine-tuned: their box encoding is incompatible")
        model = build_model(source.cfg, num_classes=len(data.names), input_size=size)
        state = source.state_dict()
        if source_names != data.names:
            skipped = [k for k in state if k.startswith("head.cls_heads.")]
            log(f"Class list differs: reinitialising {len(skipped)} classification tensors")
            state.update({k: model.state_dict()[k] for k in skipped})
        model.load_state_dict(state, strict=True)
    else:
        model = build_model(cfg.model, num_classes=len(data.names), input_size=size)
        if cfg.pretrained and not resume:
            count = load_imagenet_weights(model.backbone)
            log(f"Loaded {count} ImageNet backbone tensors")
    model.to(device)

    entry = data.split("train")
    train_set = DetectionDataset(
        entry.images,
        entry.annotations,
        size,
        model.cfg.mean,
        model.cfg.std,
        augment=True,
        mosaic=cfg.mosaic,
        category_ids=data.category_ids,
    )
    if len(train_set) == 0:
        raise ConfigError("Training split is empty")
    loader = DataLoader(
        train_set,
        batch_size=cfg.batch,
        shuffle=True,
        num_workers=cfg.workers,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
        drop_last=len(train_set) >= cfg.batch,
        worker_init_fn=_seed_worker,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    criterion = DetectionLoss(model.cfg, assigner=cfg.assigner, iou_mode=cfg.iou_loss)
    optimizer = build_optimizer(model, cfg)
    amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = ModelEMA(model, cfg.ema_decay)
    updates_per_epoch = math.ceil(len(loader) / cfg.accumulate)
    total_steps = updates_per_epoch * cfg.epochs
    warmup = min(int(cfg.warmup_epochs * updates_per_epoch), total_steps // 2)

    start, step, best, stale = 0, 0, -1.0, 0
    if resume:
        if "training" not in resume:
            raise ConfigError(f"{cfg.resume} has no training state to resume")
        state = resume["training"]
        if resume["names"] != data.names:
            raise ConfigError("Resume checkpoint class names differ from the dataset")
        model.load_state_dict(state["raw_model"], strict=True)
        ema.model.load_state_dict(resume["model"], strict=True)
        ema.updates = state["ema_updates"]
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start, step, best, stale = state["epoch"] + 1, state["step"], state["best"], state["stale"]
        log(f"Resuming from epoch {start + 1}")

    metadata = {
        "config": asdict(cfg),
        "microdet": __version__,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
        "splits": {n: sha256(s.annotations) for n, s in data.splits.items()},
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    history_path = out / "history.csv"
    columns = ["epoch", "lr", "loss", "cls", "box", "dfl", "mAP50_95", "mAP50", "seconds"]
    if not resume:
        with open(history_path, "w", newline="") as f:
            csv.writer(f).writerow(columns)

    last_metrics = None
    for epoch in range(start, cfg.epochs):
        t0 = time.time()
        model.train()
        frozen = epoch < cfg.freeze_backbone
        model.backbone.requires_grad_(not frozen)
        if frozen:
            model.backbone.eval()
        if cfg.close_mosaic and epoch >= cfg.epochs - cfg.close_mosaic:
            train_set.mosaic = 0.0
        sums = {"loss": 0.0, "cls": 0.0, "box": 0.0, "dfl": 0.0}
        optimizer.zero_grad(set_to_none=True)
        for i, (images, targets) in enumerate(loader):
            lr = lr_at(step, total_steps, warmup, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr
            images = images.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp):
                outputs = model(images)
            loss, parts = criterion(*outputs, targets)
            if not torch.isfinite(loss):
                raise MicroDetError(f"Non-finite loss at epoch {epoch + 1}, batch {i + 1}; training stopped")
            scaler.scale(loss / cfg.accumulate).backward()
            if (i + 1) % cfg.accumulate == 0 or i + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
                step += 1
            sums["loss"] += loss.item()
            for key in ("cls", "box", "dfl"):
                sums[key] += parts[key].item()
        means = {k: v / len(loader) for k, v in sums.items()}

        evaluate = (epoch + 1) % cfg.val_interval == 0 or epoch + 1 == cfg.epochs
        improved = False
        metrics = None
        if evaluate:
            metrics = last_metrics = validate(ema.model, data, "val", batch=cfg.batch, workers=cfg.workers)
            score = metrics["mAP50_95"] or 0.0
            improved = score > best
            best, stale = (score, 0) if improved else (best, stale + 1)
        training_state = {
            "raw_model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "ema_updates": ema.updates,
            "epoch": epoch,
            "step": step,
            "best": best,
            "stale": stale,
        }
        checkpoint.atomic_save(
            checkpoint.pack(ema.model, data.names, training=training_state), weights_dir / "last.ckpt"
        )
        if improved:
            checkpoint.atomic_save(
                checkpoint.pack(ema.model, data.names, epoch=epoch + 1, metrics=metrics, run=metadata),
                weights_dir / "best.pt",
            )
        row = [
            epoch + 1,
            f"{lr:.6g}",
            *(f"{means[k]:.5f}" for k in ("loss", "cls", "box", "dfl")),
            f"{metrics['mAP50_95']:.5f}" if metrics else "",
            f"{metrics['mAP50']:.5f}" if metrics else "",
            f"{time.time() - t0:.1f}",
        ]
        with open(history_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        losses = " ".join(f"{k} {means[k]:.3f}" for k in ("cls", "box", "dfl"))
        message = f"epoch {epoch + 1}/{cfg.epochs} loss {means['loss']:.3f} ({losses})"
        if metrics:
            message += f" | val mAP50-95 {metrics['mAP50_95']:.4f} mAP50 {metrics['mAP50']:.4f}"
        log(f"{message} | {time.time() - t0:.0f}s")
        if cfg.patience and stale >= cfg.patience:
            log(f"Early stopping after {stale} validations without improvement")
            break
    return {"output": str(out), "best_mAP50_95": best if best >= 0 else None, "last_metrics": last_metrics}
