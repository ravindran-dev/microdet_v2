# Changelog

## 2.0.0.dev0 (unreleased)

Breaking: `src.*` scripts and `microdet.toml` removed; use the `microdet` package and CLI.

Fixed: box regression ceiling of 14 px, missing IoU-loss gradients, ImageNet weights not loading, mismatched
inference normalisation, train/validation overlap, precision x recall reported as mAP, single-class pipeline,
silent weight mismatches, implicit resume.

Added: SDK, CLI, COCO evaluation, dataset tools, ONNX export with parity check, model registry, benchmark,
terminal UI (`microdet tui`), MicroDet Studio (React: image, video, camera, models, datasets, train, validate,
benchmark, export), tests including browser tests, CI workflow.
