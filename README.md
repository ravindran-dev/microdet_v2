# MicroDet

A small anchor-free object detector with its own PyTorch implementation, a command line, a Python SDK, a
terminal UI and a local web Studio. Version 2.0.0.dev0: unreleased, not on PyPI.

![MicroDet Studio models page](docs/screenshots/models.png)

## Status

| | |
|---|---|
| Trained model | MicroDet-N, person class, one small drone dataset |
| Held-out test | mAP50-95 0.483, mAP50 0.872 on 203 images ([details](docs/RESULTS.md)) |
| Size | 1.57 M parameters, 6.5 MB |
| Published weights | none: the bundled images have no established licence |
| Compared with other detectors | not yet |

The earlier 0.1 code did not produce a working detector; [docs/AUDIT.md](docs/AUDIT.md) records why. What is
finished and what is not: [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

## Install

Python 3.12 or newer, from a checkout:

    python -m venv .venv && . .venv/bin/activate
    pip install -e ".[train,onnx,web,tui]"
    microdet doctor

## Quick start

No weights can be downloaded, so train on your own COCO-format data first
([dataset file format](configs/datasets/drone_person.yaml)):

    microdet dataset validate data=data.yaml
    microdet train data=data.yaml model=microdet-n epochs=100 output=runs/first
    microdet val model=runs/first/weights/best.pt data=data.yaml split=test
    microdet predict model=runs/first/weights/best.pt source=image.jpg
    microdet export model=runs/first/weights/best.pt format=onnx
    microdet export model=runs/first/weights/best.pt precision=int8 data=data.yaml   # smaller, accuracy-checked

## Python

```python
from microdet import MicroDet

model = MicroDet("runs/first/weights/best.pt")
results = model.predict("image.jpg", conf=0.25)
results[0].save("output.jpg")
```

## Interfaces

* **CLI**: scriptable; `--json` keeps stdout machine readable.
* **Terminal UI**: `microdet tui`, keyboard first, with cancellable jobs.
* **Studio**: `microdet studio model=best.pt`, then open http://127.0.0.1:8000. Image, video and camera
  detection, model and dataset browsing, training, validation, benchmarks and export. Detection can also run
  in the browser itself (choose "This browser" and an exported `.onnx` file): images are not uploaded.

All commands, keys and options: [docs/USAGE.md](docs/USAGE.md).

## Models

| id | parameters (1 class) | trained here |
|----|----------------------|--------------|
| microdet-n | 1.57 M | yes |
| microdet-t | 2.83 M | no |
| microdet-s | 4.75 M | no |
| microdet-m | 8.85 M | no |

ShuffleNetV2 backbone, GhostPAN neck, distribution-focal regression head, task-aligned assignment. See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the [model card](model_cards/microdet-n-person.md).

## Troubleshooting

* `microdet doctor` reports missing optional packages and GPU visibility.
* Shell completion: `microdet completion bash|zsh|fish|powershell` (instructions at the top of the output).
* Out of GPU memory: lower `batch`, or use `accumulate`.
* Camera in Studio needs `localhost` or HTTPS and browser permission.
* Old `microdet.toml` and `python -m src...` commands were removed. `microdet migrate` converts old
  checkpoints, but their box encoding is broken, so retrain.

## More

[Results](docs/RESULTS.md) · [Verification](docs/VERIFICATION.md) · [Decisions](docs/DECISIONS.md) ·
[Roadmap](docs/ROADMAP.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) ·
[Changelog](CHANGELOG.md)

## Responsible use

Person detection here is an object category only. Do not use MicroDet for identification, tracking people,
targeting, weapons, autonomous pursuit or automated enforcement. Detections can be missed or wrong.

## Licence

Code: GPL-3.0-or-later ([LICENSE](LICENSE)). This does not cover the bundled images or weights trained on them.

##  Author - **Ravindran S** 


Developer • ML Enthusiast • Neovim Customizer • Linux Power User  

Hi! I'm **Ravindran S**, an engineering student passionate about:

-  Linux & System Engineering  
-  AIML (Artificial Intelligence & Machine Learning)  
-  Full-stack Web Development  
-  Hackathon-grade project development  





## 🔗 Connect With Me

You can reach me here:

###  **Socials**
<a href="https://www.linkedin.com/in/ravindran-s-982702327" target="_blank">
  <img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white">
</a>


<a href="https://github.com/ravindran-dev" target="_blank">
  <img src="https://img.shields.io/badge/GitHub-111111?style=for-the-badge&logo=github&logoColor=white">
</a>


###  **Contact**
<a href="mailto:ravindrans.dev@gmail.com" target="_blank">
  <img src="https://img.shields.io/badge/Gmail-D14836?style=for-the-badge&logo=gmail&logoColor=white">
</a>
