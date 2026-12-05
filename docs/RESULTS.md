# Measured results (2026-12-05)

Only MicroDet-N has been trained. These numbers describe one person-detection dataset of 1,341 drone images
whose licence is not established (see [AUDIT.md](AUDIT.md)). They are not comparable with COCO benchmarks.

## Training

`microdet train config=configs/training/drone_person.yaml`: 120 epochs, 640x640, batch 16, AdamW, ImageNet
backbone, RTX 4050 Laptop GPU, about 2.3 h of epoch time. The run was paused and resumed from `last.ckpt`.
Splits: 934 train, 204 val, 203 test images, grouped to limit leakage (DECISIONS.md, item 8).
`best.pt` was selected on val mAP50-95.

## Accuracy

`microdet val model=best.pt data=configs/datasets/drone_person.yaml split=<split>`

| split | images | mAP50-95 | mAP50 | AP75 | AP small | AP medium | AP large | AR100 |
|-------|--------|----------|-------|------|----------|-----------|----------|-------|
| val (used for selection) | 204 | 0.510 | 0.897 | 0.516 | 0.391 | 0.575 | 0.666 | 0.606 |
| **test (held out)** | 203 | **0.483** | **0.872** | 0.475 | 0.372 | 0.570 | 0.575 | 0.570 |

At confidence >= 0.25 and IoU 0.5 (threshold metrics, not AP):

| split | precision | recall | F1 | TP | FP | FN |
|-------|-----------|--------|----|----|----|----|
| val | 0.673 | 0.912 | 0.774 | 556 | 270 | 54 |
| test | 0.712 | 0.883 | 0.788 | 624 | 252 | 83 |

The legacy checkpoint scored 0.0054 % precision and 0.148 % recall on its own training images (AUDIT.md). The
splits and metric code differ, so this is not a like-for-like comparison.

## Latency

Intel i5-13420H (8 torch threads) and RTX 4050 Laptop GPU, mains power, torch 2.15.0, ONNX Runtime 1.32.0.
`microdet benchmark model=<file> device=<d> runs=300 warmup=30`, synthetic 1280x720 input, 640x640 model input,
batch 1. End to end is preprocess + forward + NMS.

| runtime | forward p50 / p95 ms | end to end p50 / p95 ms | images/s | peak VRAM MB |
|---------|----------------------|-------------------------|----------|--------------|
| PyTorch CUDA FP32 | 5.8 / 35.3 | 16.8 / 101.4 | 59 | 34 |
| PyTorch CUDA FP16 | 8.1 / 55.1 | 18.9 / 115.7 | 53 | 22 |
| PyTorch CPU FP32 | 72.5 / 235.3 | 86.0 / 295.1 | 12 | |
| ONNX Runtime CPU FP32 | 44.5 / 172.7 | 61.5 / 213.8 | 16 | |

Read the tail figures with care. This was a laptop with other programs running, and p95 varied widely between
runs: a separate 100-run CUDA FP32 benchmark started from Studio gave end to end p50 17.3 ms, p95 23.6 ms.
FP16 saved memory and was not faster here. Preprocessing (about 10 ms p50) dominates GPU end-to-end time.

## Size and export

| item | value |
|------|-------|
| parameters | 1,568,339 |
| `best.pt` | 6.52 MB, SHA-256 `f899379102368836cedda81dde8a08bf867d8441425b0891097b52040d82e5e5` |
| ONNX (FP32, decode included, NMS excluded) | 7.00 MB, SHA-256 `e18356bfb9f17fba7d4d43c8058788f92bf04132c8fa6b0ea0c0b0f6840820d9` |
| ONNX parity with PyTorch (random input) | box error 0.0003 px, score error 2.9e-7 |

## Specification targets

| target | result |
|--------|--------|
| Nano under 2 M parameters | met (1.57 M) |
| Nano FP32 weights about 8 MB or less | met (6.5 MB) |
| Forward under 5 ms on a capable desktop GPU | not shown: 5.8 ms p50 on a laptop GPU, no desktop GPU tested |
| End to end under 33 ms, at least 30 FPS | met at the median on this GPU; not at p95 in the 300-run benchmark |
| Competitive with similar baselines | **not measured** |

## Not measured

Baseline detectors, FLOPs/MACs, peak RAM, cold start, confusion matrix, calibration, robustness conditions,
external datasets, quantisation.
