"""Declarative description of each tool: form fields -> CLI arguments -> result table.

Shared by the TUI and Studio; imports neither Textual nor FastAPI.
"""

from dataclasses import dataclass

from .errors import ConfigError


@dataclass(frozen=True)
class Field:
    key: str
    label: str
    default: str = ""
    required: bool = False
    choices: tuple = ()
    kind: str = "text"  # text | int | float | path
    hint: str = ""


@dataclass(frozen=True)
class Panel:
    key: str
    title: str
    command: tuple
    fields: tuple
    about: str


DEVICE = Field("device", "Device", "auto", choices=("auto", "cpu", "cuda"))
MODEL = Field("model", "Model file", required=True, kind="path", hint=".pt, .ckpt or .onnx")

PANELS = (
    Panel(
        "predict",
        "Predict",
        ("predict",),
        (
            MODEL,
            Field("source", "Source", required=True, kind="path", hint="image, folder, video or camera index"),
            Field("conf", "Confidence", "0.25", kind="float"),
            Field("iou", "NMS IoU", "0.45", kind="float"),
            Field("classes", "Classes", hint="blank = all; comma separated"),
            Field("output", "Output folder", "runs/predict", kind="path"),
            DEVICE,
        ),
        "Detect objects. Annotated copies and JSON are written to the output folder.",
    ),
    Panel(
        "models",
        "Models",
        ("models",),
        (
            Field("action", "Action", "list", choices=("list", "download", "verify", "remove")),
            Field("id", "Model id", hint="needed for download, verify and remove"),
        ),
        "Registry and local cache. No weights are published yet.",
    ),
    Panel(
        "train",
        "Train",
        ("train",),
        (
            Field("data", "Dataset file", required=True, kind="path", hint="dataset.yaml"),
            Field("model", "Architecture or weights", "microdet-n", required=True),
            Field("epochs", "Epochs", "100", kind="int"),
            Field("imgsz", "Image size", "640", kind="int"),
            Field("batch", "Batch", "16", kind="int"),
            Field("output", "Run folder", "runs/train", kind="path"),
            Field("resume", "Resume from", kind="path", hint="blank = new run"),
            DEVICE,
        ),
        "Cancelling stops the process; resume from <run folder>/weights/last.ckpt (last finished epoch).",
    ),
    Panel(
        "validate",
        "Validate",
        ("val",),
        (
            MODEL,
            Field("data", "Dataset file", required=True, kind="path"),
            Field("split", "Split", "val", choices=("val", "test", "train")),
            Field("conf", "Operating confidence", "0.25", kind="float", hint="for precision and recall only"),
            DEVICE,
        ),
        "COCO average precision on a held-out split.",
    ),
    Panel(
        "benchmark",
        "Benchmark",
        ("benchmark",),
        (
            MODEL,
            Field("runs", "Timed runs", "100", kind="int"),
            Field("warmup", "Warmup runs", "10", kind="int"),
            Field("batch", "Batch", "1", kind="int"),
            DEVICE,
        ),
        "Latency measured on this machine.",
    ),
    Panel(
        "export",
        "Export",
        ("export",),
        (
            MODEL,
            Field("output", "ONNX file", kind="path", hint="blank = next to the model"),
            Field("imgsz", "Image size", kind="int", hint="blank = model default"),
            Field("precision", "Precision", "fp32", choices=("fp32", "fp16", "int8")),
            Field("data", "Dataset file", kind="path", hint="needed for int8: calibration (train) + accuracy (val)"),
            Field("max_drop", "Largest mAP50-95 drop", "0.02", kind="float"),
        ),
        "ONNX export, accepted only if it matches PyTorch numerically. fp16/int8 are rejected if val accuracy "
        "drops by more than the limit.",
    ),
    Panel("doctor", "Doctor", ("doctor",), (), "Environment and available runtimes."),
)
BY_KEY = {p.key: p for p in PANELS}


def build_args(panel: Panel, values: dict) -> list:
    """Validate form values and produce CLI arguments. Raises ConfigError with a readable reason."""
    clean = {}
    for f in panel.fields:
        value = str(values.get(f.key) or "").strip()
        if not value:
            if f.required:
                raise ConfigError(f"{f.label} is required")
            continue
        if f.kind in ("int", "float"):
            try:
                (int if f.kind == "int" else float)(value)
            except ValueError:
                raise ConfigError(f"{f.label} must be a{'n integer' if f.kind == 'int' else ' number'}") from None
        if f.choices and value not in f.choices:
            raise ConfigError(f"{f.label} must be one of {', '.join(f.choices)}")
        clean[f.key] = value
    args = list(panel.command)
    if panel.key == "models":
        action = clean.get("action", "list")
        args.append(action)
        if action != "list":
            if "id" not in clean:
                raise ConfigError(f"{action} needs a model id")
            args.append(clean["id"])
        return args
    # `--key=value` keeps values that start with '-' from being read as options.
    return args + [f"--{key.replace('_', '-')}={value}" for key, value in clean.items()]


def _number(value, digits=4):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _error_tables(errors) -> list:
    if not errors:
        return []
    cm = errors["confusion_matrix"]
    cal = errors["calibration"]
    return [
        (
            f"Confusion matrix (rows: ground truth, columns: prediction; conf {errors['conf']}, IoU {errors['iou']})",
            ("", *cm["labels"]),
            [(label, *(str(v) for v in row)) for label, row in zip(cm["labels"], cm["matrix"])],
        ),
        (
            "Error causes",
            ("kind", "cause", "count"),
            [("false positive", k, str(v)) for k, v in errors["false_positives"].items()]
            + [("missed object", k, str(v)) for k, v in errors["false_negatives"].items()],
        ),
        (
            f"Calibration (ECE {_number(cal['expected_calibration_error'])} all boxes, "
            f"{_number(cal['expected_calibration_error_above_conf'])} at or above conf)",
            ("score range", "detections", "mean score", "precision"),
            [
                (
                    f"{b['range'][0]:.1f}-{b['range'][1]:.1f}",
                    str(b["count"]),
                    _number(b["mean_score"]),
                    _number(b["precision"]),
                )
                for b in cal["bins"]
                if b["count"]
            ],
        ),
    ]


def tables(panel_key: str, result) -> list:
    """Turn a command's JSON result into [(title, columns, rows)]."""
    if not isinstance(result, dict):
        return []
    if panel_key == "predict":
        detections = [(r["source"], d) for r in result.get("results", []) for d in r["detections"]]
        out = [("Counts", ("class", "count"), [(k, str(v)) for k, v in result["counts"].items()])]
        if detections:
            detections.sort(key=lambda item: -item[1]["score"])
            out.append(
                (
                    "Detections (top 200 by score)",
                    ("class", "score", "x1", "y1", "x2", "y2"),
                    [
                        (d["class_name"], f"{d['score']:.3f}", *(f"{v:.0f}" for v in d["xyxy_original_pixels"]))
                        for _, d in detections[:200]
                    ],
                )
            )
        timing = result.get("mean_timing_ms", {})
        out.append(("Mean timing (ms)", ("stage", "ms"), [(k, f"{v:.1f}") for k, v in timing.items()]))
        saved = result.get("saved", [])
        out.append(("Output", ("path",), [(p,) for p in saved[:50]] or [(result["output"],)]))
        return out
    if panel_key == "validate":
        keys = ("mAP50_95", "mAP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR100")
        point = result["at_threshold"]
        return [
            (
                f"COCO metrics ({result['split']}, {result['images']} images)",
                ("metric", "value"),
                [(k, _number(result[k])) for k in keys],
            ),
            (
                f"At confidence {point['conf']}, IoU {point['iou']} (not AP)",
                ("metric", "value"),
                [(k, _number(point[k])) for k in ("precision", "recall", "f1")]
                + [(k, str(point[k])) for k in ("tp", "fp", "fn")],
            ),
            (
                "Per class",
                ("class", "AP50-95", "AP50"),
                [(n, _number(v["AP50_95"]), _number(v["AP50"])) for n, v in result["per_class"].items()],
            ),
            *_error_tables(result.get("errors")),
        ]
    if panel_key == "benchmark":
        return [
            (
                f"Latency (ms) on {result['device']}, {result['precision']}",
                ("stage", "p50", "p95", "p99"),
                [(k, *(f"{v[p]:.2f}" for p in ("p50", "p95", "p99"))) for k, v in result["latency_ms"].items()],
            ),
            (
                "Summary",
                ("metric", "value"),
                [
                    (k, str(result[k]))
                    for k in ("throughput_images_per_s", "parameters", "file_bytes", "peak_vram_mb", "model_init_ms")
                    if k in result
                ],
            ),
        ]
    if panel_key == "export" and "parity" in result:
        rows = [
            ("file", str(result["file"])),
            ("precision", result["precision"]),
            ("size (MB)", f"{result['bytes'] / 1e6:.2f}" if result.get("bytes") else "removed"),
            ("sha256", str(result.get("sha256"))),
            ("parity max box error (px)", f"{result['parity']['max_box_error_px']:.3g}"),
            ("parity max score error", f"{result['parity']['max_score_error']:.3g}"),
            ("parity", {True: "passed", False: "failed", None: "informational"}[result["parity"]["passed"]]),
        ]
        out = [("Export", ("item", "value"), rows)]
        if "accuracy" in result:
            a = result["accuracy"]
            out.append(
                (
                    f"Accuracy on {a['split']} (limit: drop <= {a['max_drop']})",
                    ("model", "mAP50-95", "mAP50"),
                    [(k, _number(a[k]["mAP50_95"]), _number(a[k]["mAP50"])) for k in a if isinstance(a[k], dict)]
                    + [("drop", _number(a["mAP50_95_drop"]), "")],
                )
            )
        return out
    if panel_key == "models" and "models" in result:
        return [
            (
                "Registry",
                ("model", "published", "installed"),
                [
                    (m["id"], "yes" if m["published"] else "no", "yes" if m["installed"] else "no")
                    for m in result["models"]
                ],
            )
        ]
    flat = []
    for key, value in result.items():
        if isinstance(value, dict):
            flat += [(f"{key}.{k}", str(v)) for k, v in value.items()]
        else:
            flat.append((key, str(value)))
    return [("Result", ("field", "value"), flat)]
