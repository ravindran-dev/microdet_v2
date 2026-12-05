# Verification report (2026-12-05)

Machine: Arch Linux, i5-13420H, RTX 4050 Laptop GPU, Python 3.12, Node 26, Google Chrome.

## Automated checks

| command | covers |
|---------|--------|
| `ruff check .` | lint |
| `pytest -q` | core, data, system, terminal UI, Studio API, Studio in a real browser |
| `npm test` in `studio/frontend` | CSV safety, filtering, hit testing, zoom, quoting, progress parsing |
| `npm run build` | strict TypeScript check and production build (JS 270 kB, 84 kB gzip; CSS 6.5 kB) |

The browser tests (`tests/e2e`) cover first run, model loading, refused paths, an undecodable file, real
inference, selecting a box by clicking the image, JSON export, threshold filtering without a new request, the
empty state, state kept across navigation, video sampling, camera start, release on leaving, permission
denial (simulated), a benchmark job, no horizontal overflow on all routes at 360/768/1280/1920 px, the narrow
navigation drawer and accessible names. Camera tests use Chrome's fake device. The untrained model they use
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

The terminal UI runs the CLI as a subprocess. There is no browser-local backend to compare.

## Accessibility

Contrast of the shared tokens (WCAG ratio): lowest pair is 6.11 in dark and 5.07 in light, all above 4.5.
Keyboard operation, visible focus, labels, live regions and reduced motion are implemented; names and layout
are tested automatically. **Not done:** a screen-reader pass and an independent accessibility audit.

## Packaging

The wheel contains the built Studio and tokens. Installed with `[web]` into a fresh virtual environment, it
reports its version and serves `/`, `/health` and `/api/v1/overview`.

## Screenshots

From real runs with the trained model: [overview](screenshots/overview.png), [models](screenshots/models.png),
[benchmarks](screenshots/benchmarks.png). Detection and dataset screenshots show unlicensed dataset images, so
they stay local in `runs/v2/screenshots/`.

## Not verified

Real camera hardware, Firefox and Safari, remote deployment behind TLS, long-running memory behaviour with
large videos, first-load and rendering performance profiles, dependency vulnerability scan.
