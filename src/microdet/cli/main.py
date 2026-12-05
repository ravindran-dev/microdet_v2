"""``microdet`` command line interface. Accepts ``--key value`` and ``key=value``."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from collections import Counter
from dataclasses import fields
from pathlib import Path

from .. import __version__
from ..errors import ConfigError, MicroDetError

EXIT_HELP = "exit codes: 0 ok, 2 usage/config, 3 missing input/model, 4 runtime, 5 validation, 130 interrupted"
_KEY_VALUE = re.compile(r"^([A-Za-z_][\w-]*)=(.*)$", re.S)


COLORS = {"green": "32", "red": "31", "yellow": "33", "bold": "1", "dim": "2"}


def color_enabled(stream, no_color=False) -> bool:
    """Colour only on a real terminal, never with --no-color, NO_COLOR or TERM=dumb."""
    if no_color or "NO_COLOR" in os.environ or os.environ.get("TERM") == "dumb":
        return False
    return hasattr(stream, "isatty") and stream.isatty()


def paint(text, color, stream=None, no_color=False) -> str:
    if not color_enabled(stream or sys.stdout, no_color):
        return text
    return f"\033[{COLORS[color]}m{text}\033[0m"


class Output:
    def __init__(self, args):
        self.json, self.quiet = args.json, args.quiet
        self.verbose = getattr(args, "verbose", False)
        self.no_color = getattr(args, "no_color", False)

    def log(self, message):
        """Progress and diagnostics: stderr, so stdout stays machine readable."""
        if not self.quiet:
            print(message, file=sys.stderr, flush=True)

    def detail(self, message):
        """Extra diagnostics shown only with --verbose (stderr)."""
        if self.verbose and not self.quiet:
            print(paint(message, "dim", sys.stderr, self.no_color), file=sys.stderr, flush=True)

    def color(self, text, color):
        return paint(text, color, sys.stdout, self.no_color)

    def result(self, data, human=None):
        if self.json:
            print(json.dumps(data, indent=2))
        elif human is not None:
            print(human)
        else:
            print(json.dumps(data, indent=2))


def cmd_version(args, out):
    out.result({"version": __version__}, f"microdet {__version__}")


def cmd_doctor(args, out):
    import platform
    from importlib import metadata

    packages = {}
    for name in (
        "torch",
        "torchvision",
        "numpy",
        "opencv-python-headless",
        "pyyaml",
        "pycocotools",
        "onnx",
        "onnxruntime",
        "onnxscript",
        "fastapi",
        "uvicorn",
    ):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    import torch

    from ..registry import cache_dir

    report = {
        "microdet": __version__,
        "python": platform.python_version(),
        "os": platform.platform(),
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "mps": torch.backends.mps.is_available(),
        "cache": str(cache_dir()),
        "packages": packages,
    }
    lines = [f"{k:<10} {v}" for k, v in report.items() if k != "packages"]
    lines += [f"  {k:<24} {v or 'not installed'}" for k, v in packages.items()]
    out.result(report, "\n".join(lines))


def cmd_models(args, out):
    from .. import registry

    if args.action == "list":
        items = list(registry.entries().values())
        rows = [f"{'MODEL':<22}{'PUBLISHED':<12}INSTALLED"]
        rows += [
            f"{e['id']:<22}{'yes' if e['published'] else 'no':<12}{'yes' if e['installed'] else 'no'}" for e in items
        ]
        return out.result({"models": items}, "\n".join(rows))
    if not args.id:
        raise ConfigError(f"models {args.action} needs a model id")
    if args.action == "download":
        path = registry.download(args.id, offline=args.offline)
        out.result({"path": str(path)}, f"Installed: {path}")
    elif args.action == "verify":
        path = registry.verify(args.id)
        out.result({"path": str(path), "verified": True}, f"Checksum OK: {path}")
    else:
        removed = registry.remove(args.id)
        out.result({"removed": removed}, "Removed" if removed else "Nothing to remove")


def _model(args):
    from ..api import MicroDet

    if not args.model:
        raise ConfigError("A model is required: model=<file.pt | file.onnx>")
    return MicroDet(args.model, offline=getattr(args, "offline", False))


def cmd_predict(args, out):
    from ..predictor import source_kind
    from ..results import CSV_COLUMNS

    if args.source is None:
        raise ConfigError("predict needs source=<image | directory | video | camera index>")
    kind = source_kind(args.source)
    save_dir = Path(args.output)
    if args.dry_run:
        return out.result({"model": args.model, "source": args.source, "kind": kind, "output": str(save_dir)})
    model = _model(args)
    options = {k: getattr(args, k) for k in ("conf", "iou", "imgsz", "max_det", "batch", "vid_stride", "allow_stream")}
    options.update(classes=args.classes.split(",") if args.classes else None, agnostic_nms=args.agnostic_nms)
    stream = model.predict(args.source, device=args.device, half=args.half, stream=True, **options)
    save_dir.mkdir(parents=True, exist_ok=True)
    records, counts, ranges, totals = [], Counter(), {}, Counter()
    frames, writer, saved, used = 0, None, [], set()
    jsonl = (
        open(save_dir / "detections.jsonl", "w", encoding="utf-8") if kind in ("video", "camera", "stream") else None
    )
    csv_file = None
    if args.save_csv:
        import csv

        csv_file = open(save_dir / "detections.csv", "w", encoding="utf-8", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(CSV_COLUMNS)
    try:
        for result in stream:
            frames += 1
            if frames == 1:
                meta = result.to_dict()
                out.log(f"MICRODET | predict  v{__version__}")
                out.log(
                    f"Model: {meta['model_id']}  Runtime: {meta['backend']}  Device: {meta['device']}  "
                    f"Precision: {meta['precision']}  Input: {'x'.join(map(str, meta['input_shape']))}"
                )
                out.log(f"Source: {args.source} ({kind})  Size: {result.orig_shape[1]}x{result.orig_shape[0]}")
                for note in result.warnings:
                    out.log(f"warning: {note}")
            for d in result.detections():
                name, score = d["class_name"], d["score"]
                counts[name] += 1
                low, high = ranges.get(name, (score, score))
                ranges[name] = (min(low, score), max(high, score))
            totals.update(result.timing_ms)
            if csv_file:
                csv_writer.writerows(result.csv_rows())
            if jsonl:
                jsonl.write(json.dumps(result.to_dict()) + "\n")
                if not args.no_save:
                    if writer is None:
                        writer, video_path = _video_writer(save_dir, args, result)
                        saved.append(str(video_path))
                    writer.write(result.plot())
                if frames % 50 == 0:
                    out.log(f"processed {frames} frames")
            else:
                records.append(result.to_dict())
                if not args.no_save:
                    stem = Path(result.source).stem if not result.source.startswith("memory") else "image"
                    name, n = f"{stem}.jpg", 1
                    while name in used:
                        n += 1
                        name = f"{stem}_{n}.jpg"
                    used.add(name)
                    target = save_dir / name
                    if Path(result.source).resolve() == target.resolve():
                        raise ConfigError("output= must differ from the source directory")
                    saved.append(str(result.save(target)))
            if args.jsonl:
                print(json.dumps(result.to_dict()), flush=True)
    finally:
        if writer:
            writer.release()
        for handle in (jsonl, csv_file):
            if handle:
                handle.close()
    if not jsonl:
        (save_dir / "detections.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    if args.jsonl:
        return
    timing = {k: round(v / frames, 3) for k, v in totals.items()}
    summary = {
        "frames": frames,
        "counts": dict(counts),
        "mean_timing_ms": timing,
        "output": str(save_dir),
        "saved": saved,
    }
    if not jsonl:
        summary["results"] = records
    rows = [f"{'CLASS':<20}{'COUNT':>7}   CONFIDENCE"]
    rows += [f"{n:<20}{c:>7}   {ranges[n][0]:.2f}-{ranges[n][1]:.2f}" for n, c in counts.most_common()]
    if not counts:
        rows = ["No detections above the confidence threshold."]
    rows.append("\nMean timing (ms): " + " | ".join(f"{k} {v:.1f}" for k, v in timing.items()))
    rows.append("(the first frame includes model warm-up; `microdet benchmark` measures steady-state latency)")
    rows.append(f"Processed {frames} frame(s)")
    rows.append(f"Saved: {saved[0] if len(saved) == 1 else save_dir}")
    rows.append(f"Result: {out.color('success', 'green')} | exit 0")
    out.result(summary, "\n".join(rows))


def _video_writer(save_dir, args, result):
    import cv2

    fps = 0.0
    if Path(str(args.source)).is_file():
        probe = cv2.VideoCapture(str(args.source))
        fps = probe.get(cv2.CAP_PROP_FPS)
        probe.release()
    h, w = result.orig_shape
    path = save_dir / "annotated.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), (fps or 25.0) / args.vid_stride, (w, h))
    if not writer.isOpened():
        raise MicroDetError("Cannot create the output video (no mp4v encoder available); use --no-save")
    return writer, path


def cmd_train(args, out):
    from ..data.config import read_mapping
    from ..engine.trainer import TrainConfig, train

    values = dict(read_mapping(args.config)) if args.config else {}
    for f in fields(TrainConfig):
        given = getattr(args, f.name, None)
        if given is not None:
            values[f.name] = given
    # `model=` may be an architecture name/config or weights to fine-tune.
    model = str(values.get("model", ""))
    if model.endswith((".pt", ".ckpt")) and Path(model).is_file():
        values["weights"] = values.pop("model")
    elif model.endswith((".yaml", ".yml", ".toml", ".pt")):
        values["model"] = Path(model).stem
    cfg = TrainConfig.from_dict(values)
    if args.dry_run:
        from dataclasses import asdict

        return out.result(asdict(cfg))
    summary = train(cfg, log=out.log)
    out.result(summary, f"Training finished. Best val mAP50-95: {summary['best_mAP50_95']}; run in {summary['output']}")


def cmd_val(args, out):
    if not args.data:
        raise ConfigError("val needs data=<dataset.yaml>")
    metrics = _model(args).val(
        args.data, split=args.split, device=args.device, batch=args.batch, workers=args.workers, report_conf=args.conf
    )
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(metrics, indent=2) + "\n")

    def f(v):
        return "n/a" if v is None else f"{v:.4f}"

    t = metrics["at_threshold"]
    rows = [f"split={metrics['split']} images={metrics['images']} input={metrics['input_size']}"]
    rows += [
        f"{k:<10}{f(metrics[k])}" for k in ("mAP50_95", "mAP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR100")
    ]
    rows.append(
        f"At conf>={t['conf']}, IoU {t['iou']} (not AP): precision {f(t['precision'])} "
        f"recall {f(t['recall'])} F1 {f(t['f1'])}  TP {t['tp']} FP {t['fp']} FN {t['fn']}"
    )
    rows += [f"class {n}: AP50-95 {f(v['AP50_95'])} AP50 {f(v['AP50'])}" for n, v in metrics["per_class"].items()]
    e = metrics["errors"]
    rows.append("False positives: " + ", ".join(f"{k} {v}" for k, v in e["false_positives"].items()))
    rows.append("Missed objects:  " + ", ".join(f"{k} {v}" for k, v in e["false_negatives"].items()))
    c = e["calibration"]
    rows.append(
        f"Calibration error (ECE, score vs precision): {f(c['expected_calibration_error'])} over all "
        f"{c['detections']} boxes; {f(c['expected_calibration_error_above_conf'])} for boxes >= conf"
    )
    if args.output:
        rows.append(f"Confusion matrix, calibration bins and worst images: {args.output}")
    out.result(metrics, "\n".join(rows))


def cmd_export(args, out):
    model = _model(args)
    output = args.output or str(Path(args.model).with_suffix("." + args.format))
    if not args.output and args.precision != "fp32":
        output = str(Path(output).with_name(f"{Path(output).stem}-{args.precision}.onnx"))
    manifest = model.export(
        format=args.format,
        output=output,
        imgsz=args.imgsz,
        dynamic_batch=not args.static_batch,
        precision=args.precision,
        data=args.data,
        calib_images=args.calib_images,
        max_drop=args.max_drop,
        log=out.log,
    )
    parity = manifest["parity"]
    verdict = {True: "passed", False: "failed", None: "informational"}[parity["passed"]]
    lines = [
        f"Exported {output} ({manifest['bytes'] / 1e6:.2f} MB, {manifest['precision']})",
        f"Parity vs PyTorch (random input): box {parity['max_box_error_px']:.2g}px, "
        f"score {parity['max_score_error']:.2g} -> {verdict}",
    ]
    if "accuracy" in manifest:
        a = manifest["accuracy"]
        lines.append(
            f"Val mAP50-95: fp32 {a['fp32']['mAP50_95']:.4f}, {manifest['precision']} "
            f"{a[manifest['precision']]['mAP50_95']:.4f} "
            f"(drop {a['mAP50_95_drop']:.4f}, limit {a['max_drop']}) -> passed"
        )
    out.result(manifest, "\n".join(lines))


def cmd_benchmark(args, out):
    report = _model(args).benchmark(
        device=args.device, half=args.half, imgsz=args.imgsz, batch=args.batch, warmup=args.warmup, runs=args.runs
    )
    out.result(report)


def cmd_info(args, out):
    out.result(_model(args).info())


def cmd_migrate(args, out):
    from .. import checkpoint

    if not args.source:
        raise ConfigError("migrate needs source=<legacy.ckpt>")
    data = checkpoint.read(args.source)
    if not checkpoint.is_legacy(data):
        raise ConfigError(f"{args.source} is not a MicroDet 0.1 checkpoint")
    target = Path(args.output or Path(args.source).with_suffix(".v2.pt"))
    if target.exists():
        raise ConfigError(f"Refusing to overwrite {target}")
    checkpoint.atomic_save(checkpoint.convert_legacy(data, args.names.split(",")), target)
    out.log(f"warning: {checkpoint.LEGACY_WARNING}")
    out.result({"output": str(target)}, f"Wrote {target}")


def cmd_dataset(args, out):
    from ..data import load_data_config, tools

    if args.action == "validate":
        if not args.data:
            raise ConfigError("dataset validate needs data=<dataset.yaml>")
        config = load_data_config(args.data)
        report = {name: tools.validate_coco(s.images, s.annotations) for name, s in config.splits.items()}
        ok = all(r["ok"] for r in report.values())
        out.result({"ok": ok, "splits": report})
        return 0 if ok else 5
    if not args.output:
        raise ConfigError(f"dataset {args.action} needs output=")
    if args.action == "split":
        if not (args.data and args.images):
            raise ConfigError("dataset split needs data=<coco.json> images=<dir> output=<dir>")
        ratios = tuple(float(v) for v in args.ratios.split(","))
        return out.result(
            tools.split_coco(args.images, args.data, args.output, ratios, args.seed, args.hamming, args.group_regex)
        )
    if args.format == "yolo":
        if not (args.images and args.labels and args.names):
            raise ConfigError("YOLO conversion needs images= labels= names=a,b")
        return out.result(tools.yolo_to_coco(args.images, args.labels, args.names.split(","), args.output))
    if not (args.images and args.labels):
        raise ConfigError("VOC conversion needs images= labels=<xml dir>")
    return out.result(tools.voc_to_coco(args.images, args.labels, args.output))


def cmd_tui(args, out):
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise ConfigError("tui needs an interactive terminal; use the other commands in scripts")
    try:
        from ..tui.app import run
    except ImportError as exc:
        raise ConfigError(f'The TUI needs: pip install "microdet[tui]" (missing {exc.name})') from exc
    values = {k: {"model": args.model} for k in ("predict", "validate", "benchmark", "export")} if args.model else None
    return run(values)


def cmd_studio(args, out):
    from ..server.app import serve

    serve(args.model, args.host, args.port, args.device, log=out.log, workspace=args.workspace)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="print only JSON on stdout")
    common.add_argument("--quiet", action="store_true", help="suppress progress messages")
    common.add_argument("--debug", action="store_true", help="show tracebacks")
    common.add_argument("--verbose", action="store_true", help="extra diagnostics on stderr")
    common.add_argument("--no-color", action="store_true", help="never colour output (also: NO_COLOR, TERM=dumb)")
    parser = argparse.ArgumentParser("microdet", description="MicroDet object detection", epilog=EXIT_HELP)
    parser.add_argument("--version", action="version", version=f"microdet {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")

    def add(name, func, help):
        p = sub.add_parser(name, parents=[common], help=help, description=help, epilog=EXIT_HELP)
        p.set_defaults(func=func)
        return p

    def model_args(p, device=True):
        p.add_argument("--model", help="weights file (.pt, .ckpt, .onnx) or registry id")
        p.add_argument("--offline", action="store_true", help="never download")
        if device:
            p.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N, mps (default: auto)")

    add("version", cmd_version, "print the version")
    add("doctor", cmd_doctor, "show environment and available runtimes")
    p = add("models", cmd_models, "list, download, verify or remove registry models")
    p.add_argument("action", choices=("list", "download", "verify", "remove"))
    p.add_argument("id", nargs="?")
    p.add_argument("--offline", action="store_true")

    p = add("predict", cmd_predict, "detect objects in images, folders, video or a camera")
    model_args(p)
    p.add_argument("--source")
    p.add_argument("--output", default="runs/predict", help="output directory (default: runs/predict)")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--imgsz", type=int)
    p.add_argument("--max-det", type=int, default=300)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--classes", help="comma-separated class names or ids")
    p.add_argument("--vid-stride", type=int, default=1, help="process every Nth video frame")
    for flag in ("--agnostic-nms", "--half", "--no-save", "--save-csv", "--jsonl", "--dry-run", "--allow-stream"):
        p.add_argument(flag, action="store_true")

    p = add("train", cmd_train, "train or fine-tune a model")
    p.add_argument("--config", help="YAML/TOML file with training options")
    p.add_argument("--dry-run", action="store_true")
    from_defaults = (
        "data model epochs imgsz batch workers device output seed optimizer lr final_lr_fraction "
        "weight_decay warmup_epochs accumulate clip_grad ema_decay amp pretrained weights resume "
        "freeze_backbone assigner iou_loss mosaic close_mosaic val_interval patience"
    ).split()
    for name in from_defaults:
        p.add_argument("--" + name.replace("_", "-"), dest=name)

    p = add("val", cmd_val, "COCO evaluation on a held-out split")
    model_args(p)
    p.add_argument("--data")
    p.add_argument("--split", default="val", choices=("train", "val", "test"))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--conf", type=float, default=0.25, help="operating point for precision/recall")
    p.add_argument("--output", help="write full metrics JSON here")

    p = add("export", cmd_export, "export to ONNX with a parity check")
    model_args(p, device=False)
    p.add_argument("--format", default="onnx")
    p.add_argument("--imgsz", type=int)
    p.add_argument("--static-batch", action="store_true")
    p.add_argument("--precision", default="fp32", choices=("fp32", "fp16", "int8"))
    p.add_argument("--data", help="dataset.yaml: int8 calibration (train split) and accuracy check (val split)")
    p.add_argument("--calib-images", type=int, default=100, help="int8 calibration images (default: 100)")
    p.add_argument("--max-drop", type=float, default=0.02, help="largest accepted val mAP50-95 drop (default: 0.02)")
    p.add_argument("--output")

    p = add("benchmark", cmd_benchmark, "measure latency on this machine")
    model_args(p)
    p.add_argument("--imgsz", type=int)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--half", action="store_true")

    model_args(add("info", cmd_info, "describe a model"), device=False)

    p = add("migrate", cmd_migrate, "convert a MicroDet 0.1 checkpoint")
    p.add_argument("--source")
    p.add_argument("--output")
    p.add_argument("--names", default="person")

    p = add("dataset", cmd_dataset, "validate, split or convert datasets")
    p.add_argument("action", choices=("validate", "split", "convert"))
    for name in ("--data", "--images", "--labels", "--output", "--names", "--group-regex"):
        p.add_argument(name)
    p.add_argument("--format", choices=("yolo", "voc"), default="yolo")
    p.add_argument("--ratios", default="0.7,0.15,0.15")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hamming", type=int, default=10)

    p = add("tui", cmd_tui, "interactive terminal workspace")
    p.add_argument("--model", help="prefill the model path")

    p = add("studio", cmd_studio, "local web interface for image detection")
    p.add_argument("--model", action="append", default=[], help="weights file to serve (repeatable)")
    p.add_argument("--workspace", default=".", help="folder that Studio tools may read and write")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="auto")

    p = add("completion", cmd_completion, "print a shell completion script")
    p.add_argument("shell", choices=("bash", "zsh", "fish", "powershell"))
    return parser


def cmd_completion(args, out):
    from .completion import script

    print(script(build_parser(), args.shell), end="")


def normalize_argv(argv, parser) -> list:
    """Rewrite ``key=value`` tokens as ``--key=value`` without touching option values."""
    switches, valued = set(), set()
    for action in parser._subparsers._group_actions[0].choices.values():
        for a in action._actions:
            (switches if a.nargs == 0 else valued).update(a.option_strings)
    out, expecting = [], False
    for token in argv:
        match = _KEY_VALUE.match(token)
        if match and not expecting:
            option = "--" + match.group(1).replace("_", "-")
            value = match.group(2)
            if option in switches:
                if value.lower() in ("true", "1"):
                    out.append(option)
                elif value.lower() not in ("false", "0"):
                    out.append(f"{option}={value}")  # argparse reports the error
            else:
                out.append(f"{option}={value}")
            continue
        out.append(token)
        expecting = token in valued
    return out


def main(argv=None) -> int:
    parser = build_parser()
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        args = parser.parse_args(normalize_argv(argv, parser))
    except SystemExit as exc:
        return int(exc.code or 0)
    if not args.command:
        parser.print_help()
        return 0
    out = Output(args)
    if args.verbose:
        logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s", stream=sys.stderr)
        shown = {k: v for k, v in vars(args).items() if k != "func"}
        out.detail(f"arguments: {json.dumps(shown, default=str)}")
    try:
        return args.func(args, out) or 0
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except MicroDetError as exc:
        if args.debug:
            raise
        print(f"{paint('error:', 'red', sys.stderr, args.no_color)} {exc}", file=sys.stderr)
        return exc.exit_code
    except ImportError as exc:
        print(
            f'error: missing optional dependency ({exc.name}); see `pip install "microdet[train,onnx,web]"`',
            file=sys.stderr,
        )
        return 4
    except Exception as exc:
        if args.debug:
            raise
        print(f"error: {type(exc).__name__}: {exc}  (use --debug for details)", file=sys.stderr)
        return 4
