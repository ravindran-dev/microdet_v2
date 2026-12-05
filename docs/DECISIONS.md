# Decisions and deviations from the specification

1. **Rebuild in `src/microdet`, delete `src.*`.** The old entry points could not coexist with an installable
   package, and their behaviour was wrong. History keeps them. Old commands no longer work.
2. **Legacy checkpoints migrate but are not usable.** Layout conversion reproduces the old raw outputs exactly
   (verified: max difference 0.0 on random input). Their regression encoding is broken, so they cannot be
   fine-tuned and inference prints a warning.
3. **argparse instead of Typer/Rich.** No extra dependency for the core CLI.
4. **Studio is React, TypeScript and Vite with plain CSS variables, not Tailwind.** The built files are committed
   so installing the Python package needs no Node.js; CI checks that they match the source. A small history
   router and native controls replace router, state and component libraries.
5. **Task-aligned assignment is the default.** Chosen on published behaviour; no ablation against centre
   sampling, ATSS or DSLA has been run here. The legacy ATSS and DSLA files were unused and were removed.
6. **Python >= 3.12** (was 3.13). Tested on 3.12; the wheel was also installed on 3.13.
7. **NumPy inputs are BGR** (OpenCV convention); PIL and tensors are RGB.
8. **Split rule for the bundled data:** union of exact hashes, perceptual hashes (Hamming <= 10) and blocks of
   ten consecutive frame numbers. These unions chain into one large group (about a third of the data), which
   lands in train. Frame blocks are a heuristic; a related scene could still cross splits.
9. **No weights are registered or published** (see the data licensing risk in AUDIT.md).
10. **Tool pages and the terminal UI run the CLI as a subprocess.** One code path, real cancellation by signal,
    and a crash cannot take the interface down. One job runs at a time; job history lasts until the server stops.
11. **Studio file tools are confined to one workspace folder and exist only on loopback.** Remote mode offers
    inference only.
12. **Browser-local inference uses an exported ONNX file chosen by the user.** The server does not convert
    models for the browser. ONNX Runtime Web runs in a Web Worker, WebGPU first, then WebAssembly with one
    thread (threads would need cross-origin isolation headers and a separate worker script). The page's
    Content-Security-Policy allows `'wasm-unsafe-eval'` (WebAssembly compilation only; `eval` stays blocked).
    The 28.7 MB runtime ships inside the Python package so Studio still makes no external requests. The
    chosen model file is kept in the browser's Cache Storage until "Forget" is pressed; media never is.
13. **Browser video is a sampled preview** (frames sent one at a time); full annotated video is a server job.
14. **Cancelled training resumes from the last finished epoch**, not mid-epoch.
15. **INT8 quantises convolutions only.** Box decoding (DFL softmax and pixel distances) stays in float,
    because 8-bit box coordinates would cost several pixels. Calibration uses train images only; the accept or
    reject decision uses val; test is reported but never used to decide. Rejected exports are deleted and their
    manifest records why.
16. **Reduced-precision random-input parity is informational for INT8.** Random input lies outside the
    calibration range, so dataset accuracy is the gate. FP16 must also pass a relaxed parity check (2 px, 0.02).
17. **Error analysis follows one operating point** (confidence 0.25, IoU 0.5) and the greedy matching of the
    threshold metrics, so its counts add up to their TP/FP/FN. Calibration is reported as detection precision
    per score bin, not as class-probability calibration.
18. **Docker binds 0.0.0.0 inside the container**, so the existing rule applies: the server refuses to start
    without `MICRODET_API_TOKEN`, and compose publishes the port on 127.0.0.1 only.
