# MicroDet Studio frontend

React, TypeScript and Vite. The build output is committed to `src/microdet/server/static/`, so installing the
Python package needs no Node.js.

    npm ci
    npm run dev      # dev server; proxies /api to `microdet studio` on port 8000
    npm test         # unit tests for the pure helpers (Node's built-in runner)
    npm run build    # type-check and rebuild the committed assets
    pytest tests/e2e # from the repository root; needs `pip install playwright` and Chrome or Chromium

Colours come from `src/microdet/tokens.json`, shared with the terminal UI. Tool forms are generated from
`/api/v1/tools`, which is built from `microdet.forms`, also shared with the terminal UI.
