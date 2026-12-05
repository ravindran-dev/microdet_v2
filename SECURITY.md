# Security

Report vulnerabilities privately through GitHub's "Report a vulnerability" on this repository, not in a public
issue.

Measures in place: weights loaded with `weights_only=True` and strict key matching; allowlisted model config
fields; checksummed HTTPS downloads; Studio binds to loopback, checks Host and Origin, limits upload size and
pixel count, bounds concurrent jobs, requires a token for non-loopback binding and does not write uploads to disk. Studio
file tools are limited to loopback and one workspace folder, accept only declared fields, run the CLI without a
shell, and report workspace-relative paths. Pages are served with a Content-Security-Policy that allows only
same-origin resources; `'wasm-unsafe-eval'` permits WebAssembly compilation for browser-local inference but
not JavaScript `eval`. A browser model is checked against its manifest's SHA-256 when the manifest is given.
The Docker setup runs as a non-root user with a read-only filesystem, no capabilities and a token-protected
port published on loopback.

Not done: dependency scanning, TLS (use a reverse proxy), independent review.

## Responsible use

Person detection here is an object category only. The project does not do identification, re-identification,
attribute inference or tracking, and must not drive weapons, autonomous pursuit or automated enforcement.
Detections can be missed or wrong; keep a human in the loop where it matters.
