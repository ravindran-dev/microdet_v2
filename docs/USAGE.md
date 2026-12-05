# Usage

## Install (from a checkout)

    pip install -e ".[train,onnx,web]"     # use ".[dev]" for tests

`microdet` is not published on PyPI, and the name has not been checked for availability.

## Command line

Both `--key value` and `key=value` work.

    microdet doctor
    microdet dataset validate data=configs/datasets/drone_person.yaml
    microdet train config=configs/training/drone_person.yaml
    microdet train data=data.yaml model=runs/x/weights/best.pt epochs=30        # fine-tune
    microdet train data=data.yaml resume=runs/x/weights/last.ckpt output=runs/x epochs=120
    microdet val model=best.pt data=data.yaml split=test
    microdet predict model=best.pt source=image.jpg                # also folders and videos
    microdet predict model=best.pt source=0                        # webcam, Ctrl+C to stop
    microdet export model=best.pt format=onnx
    microdet export model=best.pt precision=fp16 data=data.yaml          # checked on val
    microdet export model=best.pt precision=int8 data=data.yaml          # calibrated on train, checked on val
    microdet val model=best.onnx data=data.yaml split=test               # evaluate an exported file
    microdet benchmark model=best.pt device=cpu
    microdet studio model=best.pt
    microdet migrate source=old.ckpt

`--json` prints only JSON on stdout; progress goes to stderr. `--verbose` adds diagnostics on stderr,
`--no-color` (or `NO_COLOR`, `TERM=dumb`, or a pipe) keeps output plain.

`val output=report.json` also writes an `errors` section: confusion matrix (with a background row and column),
false positives by cause (background, localization, duplicate, classification), missed objects by cause
(low confidence, localization, classification, missed), calibration bins with expected calibration error, and
the images with the most errors.

FP16/INT8 exports are removed if val mAP50-95 drops by more than `max-drop` (default 0.02); the manifest
next to the file records the measurement either way.

Shell completion: `microdet completion bash > ~/.local/share/bash-completion/completions/microdet`, or for zsh
add `source <(microdet completion zsh)` to `~/.zshrc`; `fish` and `powershell` are also available.
Exit codes: 0 ok, 2 usage/config, 3 missing input/model, 4 runtime, 5 validation, 130 interrupted.

## Python

    from microdet import MicroDet

    model = MicroDet("best.pt")
    results = model.predict("image.jpg", conf=0.25, iou=0.45)
    results[0].save("out.jpg")
    for r in model.predict("video.mp4", stream=True):
        ...
    model.val("data.yaml", split="test")
    model.export(format="onnx")
    MicroDet("microdet-n").train(data="data.yaml", epochs=100)

## Datasets

COCO JSON with a small YAML file (see `configs/datasets/drone_person.yaml`).

    microdet dataset convert format=yolo images=imgs labels=lbls names=cat,dog output=all.json
    microdet dataset convert format=voc  images=imgs labels=xml output=all.json
    microdet dataset split data=all.json images=imgs output=splits

## Model registry

`microdet models list` shows built-in ids; none has published weights. A private registry can be supplied with
`MICRODET_REGISTRY=models.json` containing `{"models": [{"id", "url", "sha256"}]}`. Downloads are HTTPS,
checksummed, atomic and cached (`MICRODET_CACHE` overrides the location).

## Terminal UI

    pip install -e ".[tui]"
    microdet tui

| key | action |
|-----|--------|
| ctrl+r | run the current form |
| ctrl+c | cancel the running job |
| / | search |
| ctrl+t | change theme |
| ? | help |
| q | quit |

## Studio

    microdet studio model=best.pt workspace=.

Serves http://127.0.0.1:8000. Image, video preview and camera detection work from files and devices in the
browser. Model loading, datasets, training, validation, benchmarks and export act only on files inside
`workspace`. API docs are at `/api/docs` (its viewer loads from a CDN). Binding another host requires
`MICRODET_API_TOKEN`, enables inference only, and needs TLS in front of it.

**Running detection in the browser.** In Detect (image, video preview or camera), choose "This browser" and
select an `.onnx` file from `microdet export`, plus its `.json` manifest to verify the checksum. ONNX Runtime
Web runs it with WebGPU, or WebAssembly where WebGPU is unavailable; the top bar shows which. Images and frames
stay on the device. The model file is cached in the browser until you press "Forget cached model".

**Docker** (not yet built and tested):

    mkdir -p models && cp runs/x/weights/best.pt models/
    MICRODET_API_TOKEN=$(openssl rand -hex 24) docker compose up --build

The port is published on 127.0.0.1:8000 only; requests need `Authorization: Bearer <token>`. A GPU variant:
`docker compose --profile gpu up --build studio-gpu`. Frontend development:
[studio/frontend/README.md](../studio/frontend/README.md).
