# Roadmap

Next, in order:

1. Establish the licence of the bundled images, or replace them with data that permits publication.
2. Ablations on the corrected baseline: assigner (tal/center), IoU loss, mosaic, input size.
3. Train and compare T/S; compare against NanoDet-Plus and a YOLO nano baseline on the same splits.
4. Error analysis on more data; reliability plots in Studio (the numbers are reported already).
5. Runtime: ONNX Runtime GPU, OpenVINO / TensorRT; measure FP16/INT8 where they should pay off (GPU, ARM).
6. Studio: persistent job history; multi-threaded WebAssembly behind cross-origin isolation.
7. Accessibility pass with a screen reader; first-load and memory profiling.
8. Release: first CI run, build the Docker image, SBOM, vulnerability scan, publish decisions.

Not started: DDP, knowledge distillation, hyperparameter tuning, new backbone/neck research.
