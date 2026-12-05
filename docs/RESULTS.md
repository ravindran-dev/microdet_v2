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

### Where the errors come from (test split)

From `microdet val ... split=test output=report.json` (`errors` section), at confidence 0.25 and IoU 0.5:

| false positives (252) | count | missed people (83) | count |
|-----------------------|-------|--------------------|-------|
| background (overlaps no person) | 125 | found, but scored below 0.25 | 43 |
| box poorly placed (0.1 <= IoU < 0.5) | 112 | box poorly placed | 34 |
| duplicate of a found person | 15 | nothing near them | 6 |

With one class there is no class confusion. Calibration (score against how often a box is correct): boxes
scored 0.6-0.9 are correct more often than their score says (0.65 -> 88 %, 0.75 -> 94 %, 0.84 -> 98 %), boxes
scored 0.2-0.5 less often (0.25 -> 11 %, 0.34 -> 15 %, 0.46 -> 36 %). Expected calibration error is 0.036 over
all 20,300 boxes kept for evaluation (dominated by near-zero scores) and 0.153 for boxes at or above 0.25.
The report also lists the images with the most errors (worst: 20 errors).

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

### Reduced precision

`microdet export model=best.pt precision=<p> data=configs/datasets/drone_person.yaml`. INT8: static QDQ,
convolutions only, calibrated on 100 train images. Accepted only if val mAP50-95 drops by at most 0.02.
Latency: ONNX Runtime 1.32 on the CPU above, 100 runs after 10 warm-up, as in the Latency section.

| ONNX | size | val mAP50-95 | test mAP50-95 | test mAP50 | CPU forward p50 / p95 ms | CPU end to end p50 ms |
|------|------|--------------|---------------|------------|--------------------------|-----------------------|
| FP32 | 7.00 MB | 0.510 | 0.483 | 0.872 | 36.7 / 54.7 | 53.3 |
| FP16 | 3.84 MB | 0.509 | 0.483 | 0.872 | 198.4 / 223.1 | 220.5 |
| INT8 | 2.65 MB | 0.495 | 0.470 | 0.864 | 45.3 / 67.2 | 67.3 |

Neither reduced model was faster on this CPU. ONNX Runtime's CPU provider has few FP16 kernels, and INT8 on this
laptop CPU did not beat FP32. They are smaller: FP16 is meant for GPU runtimes, INT8 for size-constrained
deployment. GPU and edge-device latency for them has not been measured.

### Browser (ONNX Runtime Web)

Same FP32 ONNX file and test image in Chrome, one run after warm-up. These are single runs, not a benchmark.

| backend | forward ms | start-up | agreement with the server (7 detections) |
|---------|------------|----------|-------------------------------------------|
| WebGPU (RTX 4050) | 33 | 2.3 s + 0.9 s warm-up | scores within 0.000001, boxes identical |
| WebAssembly, 1 thread | 157 | | identical |

## Specification targets

| target | result |
|--------|--------|
| Nano under 2 M parameters | met (1.57 M) |
| Nano FP32 weights about 8 MB or less | met (6.5 MB) |
| Forward under 5 ms on a capable desktop GPU | not shown: 5.8 ms p50 on a laptop GPU, no desktop GPU tested |
| End to end under 33 ms, at least 30 FPS | met at the median on this GPU; not at p95 in the 300-run benchmark |
| Competitive with similar baselines | **not measured** |

## Not measured

Baseline detectors, FLOPs/MACs, peak RAM, robustness conditions, external datasets, reduced-precision latency
on GPU or edge hardware, a browser benchmark over many runs.
