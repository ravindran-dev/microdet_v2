# Verification report (2026-12-05)

Machine: Arch Linux, i5-13420H, RTX 4050 Laptop GPU, Python 3.12, Node 26, Google Chrome.

## Automated checks

| command | covers |
|---------|--------|
| `ruff check .` | lint |
| `pytest -q` | core, data, system, terminal UI, Studio API, Studio in a real browser |
| `npm test` in `studio/frontend` | CSV safety, filtering, hit testing, zoom, quoting, progress parsing; browser letterbox, normalisation, NMS and ONNX metadata reading |
| `npm run build` | strict TypeScript check and production build (JS 286 kB, 89 kB gzip; CSS 13 kB; two fonts, 89 kB; inference worker 125 kB; ONNX Runtime WebAssembly 28.7 MB, 7.3 MB gzip, loaded only when "This browser" is used) |

The browser tests (`tests/e2e`) cover first run, model loading, refused paths, an undecodable file, real
inference, selecting a box by clicking the image, JSON export, threshold filtering without a new request, the
empty state, state kept across navigation, video sampling, camera start, release on leaving, permission
denial (simulated), a benchmark job, no horizontal overflow on all routes at 360/768/1280/1920 px, the narrow
navigation drawer, accessible names, and browser-local inference: the same image through the server and through
ONNX Runtime Web gives the same detections (count, classes, scores within 1e-4, boxes within 0.05 px), the
browser run makes no upload request, and a model that does not match its manifest checksum is refused. Camera tests use Chrome's fake device. The untrained model they use
checks wiring, not accuracy.

CI definitions exist but have **not run**: nothing has been pushed. Windows, macOS and Python 3.13 test runs
are therefore unverified.

## Parity

Same trained model, test image, confidence 0.25, IoU 0.45, CPU; 7 detections from each, compared with the
PyTorch CLI:

| path | max score difference | max box difference |
|------|----------------------|--------------------|
| Python SDK | 0 | 0 px |
| Studio server | 0 | 0 px |
| CLI with ONNX Runtime | 0.000001 | 0 px |
| Browser, ONNX Runtime Web, WebAssembly | 0 | 0 px |
| Browser, ONNX Runtime Web, WebGPU (RTX 4050, Chrome) | 0.000001 | 0 px |

The terminal UI runs the CLI as a subprocess. Dataset level: the FP32 ONNX file scores 0.4832 mAP50-95 on
the test split against 0.4830 for PyTorch.

Browser preprocessing reproduces OpenCV's fixed-point bilinear resize. On random images it matched OpenCV
exactly when shrinking (the normal case for photos larger than the model input). When enlarging small images,
under 1 % of pixels differed by one intensity level in these tests.

## Accessibility

Contrast of the shared tokens (WCAG ratio, including the raised control background): lowest pair is 6.11 in dark
and 5.07 in light, all above 4.5.
Keyboard operation, visible focus, labels, live regions and reduced motion are implemented; names and layout
are tested automatically. **Not done:** a screen-reader pass and an independent accessibility audit.

## Packaging

The wheel contains the built Studio and tokens. Installed with `[web]` into a fresh virtual environment, it
reports its version and serves `/`, `/health` and `/api/v1/overview`.

## Reduced-precision export

FP16 and INT8 exports of the trained model were accepted by the accuracy check (val mAP50-95 drop 0.0006 and
0.0142, limit 0.02). Tests also cover refusal without a dataset for INT8 and removal of a model that fails
the check. Numbers: [RESULTS.md](RESULTS.md#reduced-precision).

## Command line

Shell completion scripts for bash and zsh were loaded and exercised; fish and PowerShell scripts are generated
but untested (neither shell is installed here). Colour is used only on a terminal and is off for pipes,
`NO_COLOR`, `TERM=dumb` and `--no-color` (tested).

## Docker

`Dockerfile` and `compose.yaml` exist but **have not been built**: Docker is not installed on this machine.
Building the wheel from exactly the files the Docker context admits worked (7.5 MB, includes the Studio
assets, no images or weights).

## Redesign check

With the trained model, loading Studio, running detection and opening Datasets and Train produced no browser
errors and no requests to any other host. The first detection after the server starts is much slower than later
ones (warm-up): forward time was about 200 ms, then under 5 ms.

## Screenshots

From real runs with the trained model: [overview](screenshots/overview.png), [models](screenshots/models.png),
[benchmarks](screenshots/benchmarks.png). Detection and dataset screenshots show unlicensed dataset images, so
they stay local in `runs/v2/screenshots/`.

## Not verified

Real camera hardware, Firefox and Safari, the Docker image, remote deployment behind TLS, long-running memory behaviour with
large videos, first-load and rendering performance profiles, dependency vulnerability scan.
