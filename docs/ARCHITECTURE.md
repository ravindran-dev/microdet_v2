# Architecture

    Terminal UI (microdet.tui)    Studio tool jobs (microdet.server)
                 \_______ forms + jobs: CLI subprocess _______/
    CLI (microdet.cli)      Studio inference (in process)      Python SDK (microdet.MicroDet)
                 \___________________|_______________________/
                  predictor -> backends (PyTorch | ONNX Runtime) -> results
                  engine (train, validate) -> losses, assigners, data, evaluation
                  models (ShuffleNetV2 -> GhostPAN -> MicroDetHead)

## Network

| model | backbone | neck / head channels | head convs | parameters (1 class) |
|-------|----------|----------------------|------------|----------------------|
| microdet-n | ShuffleNetV2 1.0x | 96 | 2 | 1.57 M |
| microdet-t | ShuffleNetV2 1.0x | 160 | 2 | 2.83 M |
| microdet-s | ShuffleNetV2 1.5x | 192 | 2 | 4.75 M |
| microdet-m | ShuffleNetV2 2.0x | 256 | 3 | 8.85 M |

Only N has been trained. T, S and M are tested for shapes and parameter budget only.

## Conventions

* Boxes: `xyxy`, continuous pixels. Cell `(i, j)` at stride `s` has point `((i+.5)s, (j+.5)s)`.
* The head predicts, per side, a distribution over `0..reg_max` in **stride units**.
  `reg_max=16` covers boxes up to about 1024 px at stride 32.
* Input: RGB, letterboxed with value 114, `/255`, ImageNet mean/std (stored in the model config).
* Outputs: `cls [B,P,C]` logits, `reg [B,P,4(reg_max+1)]`; `decode` gives pixel boxes and probabilities.
* ONNX exports include decoding; NMS stays in the runtime.

## Training

Task-aligned assignment, quality focal loss, GIoU (DIoU/CIoU selectable) and distribution focal loss, each
normalised by the summed target quality. AdamW, linear warmup, cosine decay, AMP, EMA, mosaic + affine + HSV
+ flip, mosaic off for the final epochs. `best.pt` is chosen by validation COCO mAP50-95 of the EMA weights.

## Checkpoints

`.pt`/`.ckpt` files are dictionaries of tensors and plain values, read with `weights_only=True` and loaded
strictly. They carry the model config and class names. `last.ckpt` adds optimiser state for resume.
