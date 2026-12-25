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

<!-- about-the-author:start -->

<br />

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=120&section=header&text=About%20the%20Author&fontSize=30&fontColor=ffffff&fontAlignY=65&animation=fadeIn" width="100%" alt="About the Author" />

<a href="https://github.com/ravindran-dev">
  <img src="https://avatars.githubusercontent.com/ravindran-dev?size=220" width="110" alt="Ravindran S" />
</a>

<h3>Ravindran S</h3>

<a href="https://github.com/ravindran-dev">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=16&duration=2800&pause=900&color=7F3FF2&center=true&vCenter=true&width=520&height=32&lines=AI+%26+ML+Engineer;Linux+%26+Systems+Builder;Full-Stack+Developer;Edge+AI+%C2%B7+Wayland+%C2%B7+Rust" alt="AI & ML Engineer · Linux & Systems Builder · Full-Stack Developer" />
</a>

<p>
  <img src="https://img.shields.io/badge/B.E.%20CSE%20(AI%20%26%20ML)-Chennai%20Institute%20of%20Technology-7F3FF2?style=flat-square" alt="B.E. CSE (AI & ML), Chennai Institute of Technology" />
  <img src="https://img.shields.io/badge/Based%20in-Chennai%2C%20India-1f2937?style=flat-square" alt="Chennai, India" />
</p>

<sub>I build keyboard-first Linux desktops, small and fast edge-AI models, and full-stack products that run where people need them.</sub>

<br /><br />

<table>
  <tr>
    <td align="center" width="25%"><img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Animals/Penguin.png" width="36" alt="" /><br /><b>Linux &amp; Systems</b><br /><sub>Wayland desktops, Arch tooling, kernel-level security</sub></td>
    <td align="center" width="25%"><img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Hand%20gestures/Brain.png" width="36" alt="" /><br /><b>Edge AI &amp; ML</b><br /><sub>Sub-1 GFLOP vision models, local LLM agents</sub></td>
    <td align="center" width="25%"><img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Objects/Laptop.png" width="36" alt="" /><br /><b>Full-Stack</b><br /><sub>FastAPI, TypeScript and Next.js, native Kotlin</sub></td>
    <td align="center" width="25%"><img src="https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/Emojis/Objects/Keyboard.png" width="36" alt="" /><br /><b>R NVIM</b><br /><sub>A fast, keyboard-first Neovim setup</sub></td>
  </tr>
</table>

<br />

<img src="https://skillicons.dev/icons?i=py,cpp,rust,go,ts,react,fastapi,pytorch,linux,arch,docker,aws&theme=dark" alt="Python, C++, Rust, Go, TypeScript, React, FastAPI, PyTorch, Linux, Arch, Docker, AWS" />

<br /><br />

<a href="https://ravindran-dev.github.io"><img src="https://img.shields.io/badge/Portfolio-ravindran--dev.github.io-7F3FF2?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Portfolio" /></a>
<a href="https://github.com/ravindran-dev"><img src="https://img.shields.io/badge/GitHub-ravindran--dev-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub" /></a>
<a href="https://www.linkedin.com/in/ravindran-s-982702327"><img src="https://img.shields.io/badge/LinkedIn-Ravindran%20S-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn" /></a>
<br />
<a href="https://leetcode.com/u/ravindrans_dev/"><img src="https://img.shields.io/badge/LeetCode-ravindrans__dev-FFA116?style=for-the-badge&logo=leetcode&logoColor=111111" alt="LeetCode" /></a>
<a href="https://stackoverflow.com/users/32134462/ravindran-s"><img src="https://img.shields.io/badge/Stack%20Overflow-Ravindran%20S-F58025?style=for-the-badge&logo=stackoverflow&logoColor=white" alt="Stack Overflow" /></a>
<a href="mailto:ravindrans.dev@gmail.com"><img src="https://img.shields.io/badge/Email-ravindrans.dev%40gmail.com-EA4335?style=for-the-badge&logo=gmail&logoColor=white" alt="Email" /></a>

<br /><br />

<a href="https://github.com/ravindran-dev"><img src="https://img.shields.io/github/followers/ravindran-dev?label=Follow%20%40ravindran-dev&style=social" alt="Follow @ravindran-dev" /></a>

<sub>If this project helped you, a star on the repo means a lot.</sub>

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=90&section=footer" width="100%" alt="" />

</div>

<!-- about-the-author:end -->
