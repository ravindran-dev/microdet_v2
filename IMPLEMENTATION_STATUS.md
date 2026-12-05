# Implementation status (2026-12-05)

Done = implemented and exercised by tests or a recorded run. Partial = usable, with the listed gaps.
Evidence: [docs/VERIFICATION.md](docs/VERIFICATION.md), [docs/RESULTS.md](docs/RESULTS.md).

## Core milestones

| milestone | state | gaps |
|-----------|-------|------|
| M1 Correctness | partial | no external evaluation set |
| M2 Framework | done | |
| M3 Native model work | partial | N/T/S/M defined, only N trained; no ablations or new backbone/neck research |
| M4 Runtime | partial | ONNX FP32/FP16/INT8 export with accuracy gate, inference, parity and benchmark done; no TensorRT, OpenVINO or ONNX Runtime GPU; reduced precision not faster on the tested CPU |
| M5 Distribution | partial | registry, checksummed cache, wheel; no published weights or package; other platforms unverified |
| M6 Studio | done | browser-local inference verified in Chrome only |
| M7 Release qualification | partial | Dockerfile/compose written but never built; no release candidate, SBOM or vulnerability scan; CI never run |

## UI milestones

| milestone | state | gaps |
|-----------|-------|------|
| U1 Shared contracts + CLI | done | Windows paths unverified; fish/PowerShell completion untested |
| U2 Terminal UI | done | |
| U3 Studio image workflow | done | |
| U4 Media + tools | partial | browser video is a sampled preview (on the server or in the browser); annotated video is a server job without audio |
| U5 Release | partial | no screen-reader pass, performance profiling or security review; CI never run |

## Blocking a release

1. The licence of the bundled images is unknown, so neither data nor trained weights can be published.
2. No comparison with baseline detectors exists.

## Reproduce

    pip install -e ".[dev]" playwright
    ruff check . && pytest -q
    (cd studio/frontend && npm ci && npm test && npm run build)
