# Changelog

## 2.0.0.dev0 (unreleased)

Breaking: `src.*` scripts and `microdet.toml` removed; use the `microdet` package and CLI.

Fixed: box regression ceiling of 14 px, missing IoU-loss gradients, ImageNet weights not loading, mismatched
inference normalisation, train/validation overlap, precision x recall reported as mAP, single-class pipeline,
silent weight mismatches, implicit resume.

Added: SDK, CLI, COCO evaluation, dataset tools, ONNX export with parity check, model registry, benchmark,
terminal UI (`microdet tui`), MicroDet Studio (React: image, video, camera, models, datasets, train, validate,
benchmark, export; redesigned layout with locally bundled fonts and icons), terminal UI restyled to the same design, browser-local detection with ONNX Runtime Web (WebGPU or WebAssembly,
no upload, parity-tested against the server), FP16 and INT8 ONNX export with a validation accuracy gate,
`microdet val` on ONNX files, error analysis in `val` (confusion matrix, false-positive and missed-object causes,
calibration, worst images), `microdet completion`, `--verbose`, `--no-color`, Dockerfile and compose file
(not yet built), tests including browser tests, CI workflow.
