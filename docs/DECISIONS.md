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
12. **No browser-local inference.** Studio reports it as not implemented.
13. **Browser video is a sampled preview** (frames sent one at a time); full annotated video is a server job.
14. **Cancelled training resumes from the last finished epoch**, not mid-epoch.
