# Model card: MicroDet-N, drone person (local, unpublished)

**These weights are not released.** The training images show commercial stock-agency watermarks and have no
licence record. Do not distribute the weights or the data until the rights are established.

| field | value |
|-------|-------|
| Architecture | ShuffleNetV2 1.0x, GhostPAN (96 channels), anchor-free DFL head |
| Task / classes | object detection, one class: `person` |
| Input | RGB, letterboxed to 640x640, ImageNet normalisation |
| Size | 1,568,339 parameters; 6.52 MB `.pt`; 7.00 MB ONNX |
| Training data | 934 images from the bundled drone set (source and licence unknown) |
| Backbone initialisation | ImageNet ShuffleNetV2 from torchvision |
| Runtime | PyTorch, or ONNX Runtime for the exported file; CPU or CUDA |
| Code licence | GPL-3.0-or-later. No licence is granted for the weights. |

## Results

Held-out test split (203 images): mAP50-95 0.483, mAP50 0.872; at confidence 0.25, precision 0.712 and recall
0.883. Full tables and latency: [docs/RESULTS.md](../docs/RESULTS.md).

## Intended use

Research and development on aerial person detection, with a person reviewing the output.

## Unsupported uses

Identification, re-identification, tracking individuals, attribute inference, targeting, autonomous pursuit,
weapons, automated enforcement, or any safety-critical decision without human oversight.

## Known limitations

* One small dataset. Behaviour on other cameras, heights, weather, night or indoor scenes is untested.
* Small people are the weakest case (AP small 0.372).
* At confidence 0.25, about 29 % of test detections were false positives and 12 % of people were missed.
* Frames from related scenes may still cross splits, which would make test results optimistic.
* Scores are not calibrated probabilities.
