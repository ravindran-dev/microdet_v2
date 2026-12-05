# MicroDet Studio frontend

React, TypeScript and Vite. The build output is committed to `src/microdet/server/static/`, so installing the
Python package needs no Node.js.

    npm ci
    npm run dev      # dev server; proxies /api to `microdet studio` on port 8000
    npm test         # unit tests for the pure helpers (Node's built-in runner)
    npm run build    # type-check and rebuild the committed assets
    pytest tests/e2e # from the repository root; needs `pip install playwright` and Chrome or Chromium

The layout follows the "MicroDet Studio" design system made in Stitch. Inter and JetBrains Mono (SIL Open Font
License) are bundled and served locally; icons are inline SVG, so Studio makes no external requests.

Browser-local detection: `src/workers/detect.ts` runs ONNX Runtime Web (`onnxruntime-web/webgpu`) in a Web
Worker; `src/lib/localdet.ts` holds the letterbox, normalisation and NMS that mirror `src/microdet/ops.py`
(unit-tested in `test/localdet.test.ts`, parity-tested against the server in `tests/e2e`). The runtime's
WebAssembly file (28.7 MB) is emitted into the build and fetched only when "This browser" is used.

Colours come from `src/microdet/tokens.json`, shared with the terminal UI. Tool forms are generated from
`/api/v1/tools`, which is built from `microdet.forms`, also shared with the terminal UI.
