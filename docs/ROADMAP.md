# Roadmap

Next, in order:

1. Establish the licence of the bundled images, or replace them with data that permits publication.
2. Ablations on the corrected baseline: assigner (tal/center), IoU loss, mosaic, input size.
3. Train and compare T/S; compare against NanoDet-Plus and a YOLO nano baseline on the same splits.
4. Error analysis: confusion matrix, FP/FN categories, calibration plots.
5. Runtime: ONNX Runtime GPU, INT8 quantisation with accuracy check, OpenVINO / TensorRT.
6. Studio: browser-local ONNX Runtime Web; persistent job history.
7. Accessibility pass with a screen reader; first-load and memory profiling.
8. Release: first CI run, SBOM, Docker, vulnerability scan, publish decisions.

Not started: DDP, knowledge distillation, hyperparameter tuning, new backbone/neck research.
