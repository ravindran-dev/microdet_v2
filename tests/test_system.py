"""Training, SDK, CLI, export, registry and server integration tests (CPU, synthetic data)."""

import csv
import functools
import hashlib
import http.server
import io
import json
import subprocess
import sys
import threading

import cv2
import numpy as np
import pytest
import torch

from microdet import MicroDet, registry
from microdet.cli.main import main
from microdet.engine.trainer import train
from microdet.errors import ConfigError, MissingInputError, ValidationFailure


def test_train_resume_and_validate(dataset, tmp_path):
    options = dict(
        data=str(dataset),
        epochs=2,
        imgsz=160,
        batch=4,
        workers=0,
        device="cpu",
        pretrained=False,
        val_interval=1,
        output=str(tmp_path / "run"),
        close_mosaic=0,
    )
    summary = train(options, log=lambda m: None)
    assert (tmp_path / "run/weights/best.pt").is_file()
    assert set(summary["last_metrics"]["per_class"]) == {"square", "disc"}
    with pytest.raises(ConfigError, match="already holds a run"):
        train(options, log=lambda m: None)  # never resumes implicitly
    train({**options, "epochs": 3, "resume": str(tmp_path / "run/weights/last.ckpt")}, log=lambda m: None)
    rows = list(csv.DictReader(open(tmp_path / "run/history.csv")))
    assert [r["epoch"] for r in rows] == ["1", "2", "3"]
    model = MicroDet(tmp_path / "run/weights/best.pt")
    assert model.names == ["square", "disc"]
    assert model.val(dataset, device="cpu", workers=0)["images"] == 4


def test_sdk_sources_and_results(weights, image_file, tmp_path):
    model = MicroDet(weights)
    result = model.predict(image_file, conf=0.0, max_det=5, device="cpu")[0]
    assert len(result) == 5 and result.orig_shape == (90, 120)
    assert result.boxes[:, [0, 2]].max() <= 120 and result.boxes[:, [1, 3]].max() <= 90
    assert json.loads(result.to_json())["detections"][0]["class_name"] in model.names
    assert len(result.to_csv().splitlines()) == 6 and len(result.to_coco()) == 5
    assert result.save(tmp_path / "out/annotated.jpg").is_file()
    array = np.zeros((64, 64, 3), np.uint8)
    from PIL import Image

    batch = model.predict([array, Image.fromarray(array), torch.zeros(3, 64, 64)], batch=2, device="cpu")
    assert len(batch) == 3
    assert len(model.predict(torch.zeros(2, 3, 64, 64), device="cpu")) == 2
    assert len(model.predict(image_file.parent, device="cpu")) == 1
    with pytest.raises(MissingInputError):
        model.predict("nope.jpg", device="cpu")
    with pytest.raises(ConfigError, match="multiple of 32"):
        model.predict(image_file, imgsz=100, device="cpu")
    with pytest.raises(ConfigError, match="authorisation"):
        list(model.predict("rtsp://example.invalid/stream", stream=True, device="cpu"))


def test_video_is_streamed(weights, tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (96, 64))
    for _ in range(6):
        writer.write(np.zeros((64, 96, 3), np.uint8))
    writer.release()
    model = MicroDet(weights)
    with pytest.raises(ConfigError, match="stream=True"):
        model.predict(path, device="cpu")
    assert [r.frame for r in model.predict(path, stream=True, vid_stride=2, device="cpu")] == [0, 2, 4]
    assert (
        main(["predict", f"model={weights}", f"source={path}", f"output={tmp_path / 'v'}", "device=cpu", "--quiet"])
        == 0
    )
    assert len((tmp_path / "v/detections.jsonl").read_text().splitlines()) == 6
    assert (tmp_path / "v/annotated.mp4").stat().st_size > 0


def test_cli_json_is_clean_and_exit_codes(weights, image_file, tmp_path, capsys):
    assert (
        main(
            [
                "predict",
                f"model={weights}",
                "--source",
                str(image_file),
                f"output={tmp_path / 'p'}",
                "device=cpu",
                "conf=0.0",
                "max_det=3",
                "--json",
                "save_csv=true",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["frames"] == 1
    assert (tmp_path / "p/detections.csv").is_file()
    assert main(["predict", f"model={weights}", "source=missing.jpg"]) == 3
    assert main(["predict", "model=missing.pt", f"source={image_file}"]) == 3
    assert main(["predict", f"model={weights}", f"source={image_file}", "conf=7"]) == 2
    assert main(["predict", "--bogus"]) == 2
    assert main(["train", "data=x.yaml", "epochs=abc"]) == 2
    (tmp_path / "bad.pt").write_bytes(b"junk")
    assert main(["info", f"model={tmp_path / 'bad.pt'}"]) == 5
    assert main(["models", "download", "microdet-n"]) == 3
    assert main(["--help"]) == 0


def test_module_entry_point():
    out = subprocess.run([sys.executable, "-m", "microdet", "version", "--json"], capture_output=True, text=True)
    assert out.returncode == 0 and "version" in json.loads(out.stdout)


def test_onnx_export_matches_pytorch(weights, image_file, tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    model = MicroDet(weights)
    target = tmp_path / "tiny.onnx"
    manifest = model.export(output=target)
    assert manifest["parity"]["passed"] and (tmp_path / "tiny.json").is_file()
    a = model.predict(image_file, conf=0.0, max_det=20, device="cpu")[0]
    b = MicroDet(target).predict(image_file, conf=0.0, max_det=20, device="cpu")[0]
    assert a.class_ids.tolist() == b.class_ids.tolist()
    assert torch.allclose(a.boxes, b.boxes, atol=0.05) and torch.allclose(a.scores, b.scores, atol=1e-3)
    batch = MicroDet(target).predict([str(image_file)] * 3, batch=3, device="cpu")
    assert len(batch) == 3


def test_reduced_precision_exports_are_checked(weights, dataset, image_file, tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from microdet.errors import ConfigError, ValidationFailure

    model = MicroDet(weights)
    half = model.export(output=tmp_path / "half.onnx", precision="fp16")
    assert half["precision"] == "fp16" and half["parity"]["passed"]
    assert not (tmp_path / "half.fp32-reference.onnx").exists()
    loaded = MicroDet(tmp_path / "half.onnx")
    assert loaded.predict(image_file, device="cpu")[0].to_dict()["precision"] == "fp16"

    with pytest.raises(ConfigError, match="needs data"):
        model.export(output=tmp_path / "q.onnx", precision="int8")
    q = model.export(output=tmp_path / "q.onnx", precision="int8", data=dataset, calib_images=4)
    assert q["accuracy"]["passed"] and q["accuracy"]["split"] == "val"
    assert "train split" in q["reduction"]["calibration"]
    assert q["bytes"] < half["bytes"]
    # The same ONNX model evaluates through `val`, so dataset-level accuracy can be compared.
    assert MicroDet(tmp_path / "q.onnx").val(dataset, device="cpu", workers=0)["mAP50_95"] is not None

    # An accuracy drop beyond the limit removes the artifact and records why.
    with pytest.raises(ValidationFailure, match="rejected"):
        model.export(output=tmp_path / "bad.onnx", precision="int8", data=dataset, calib_images=4, max_drop=-1)
    assert not (tmp_path / "bad.onnx").exists()
    assert json.loads((tmp_path / "bad.json").read_text())["rejected"] is True


def test_registry_download_resume_and_checksum(tmp_path, monkeypatch, weights):
    served = tmp_path / "served"
    served.mkdir()
    payload = weights.read_bytes()
    (served / "m.pt").write_bytes(payload)

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(served)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/m.pt"
    listing = tmp_path / "registry.json"
    listing.write_text(
        json.dumps(
            {
                "models": [
                    {"id": "demo", "url": url, "sha256": hashlib.sha256(payload).hexdigest()},
                    {"id": "broken", "url": url, "sha256": "0" * 64},
                ]
            }
        )
    )
    monkeypatch.setenv("MICRODET_REGISTRY", str(listing))
    monkeypatch.setenv("MICRODET_CACHE", str(tmp_path / "cache"))
    try:
        with pytest.raises(MissingInputError, match="offline"):
            registry.download("demo", offline=True)
        partial = registry.cached_path("demo").with_suffix(".part")
        partial.parent.mkdir(parents=True)
        partial.write_bytes(payload[:100])  # interrupted earlier; server ignores Range -> restart
        assert registry.download("demo").read_bytes() == payload
        assert MicroDet("demo.pt", offline=True).names == ["square", "disc"]
        with pytest.raises(ValidationFailure, match="Checksum"):
            registry.download("broken")
        assert not registry.cached_path("broken").exists()
        registry.cached_path("demo").write_bytes(b"tampered")
        with pytest.raises(ValidationFailure):
            registry.verify("demo")
    finally:
        server.shutdown()


def test_server(weights, image_file):
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    from microdet.server.app import create_app

    client = fastapi_testclient.TestClient(create_app([str(weights)], "cpu"))
    assert client.get("/health").status_code == 200 and client.get("/ready").status_code == 200
    page = client.get("/")
    assert page.status_code == 200 and client.get("/detect").status_code == 200
    script = page.text.split('src="')[1].split('"')[0]
    assert client.get(script).status_code == 200
    assert client.get("/assets/..%2Fapp.py").status_code == 404 and client.get("/nope").status_code == 404
    assert client.get("/api/v1/models/tiny").json()["names"] == ["square", "disc"]
    files = {"file": ("a.png", image_file.read_bytes(), "image/png")}
    body = client.post("/api/v1/predict", files=files, data={"model": "tiny", "conf": "0"}).json()
    assert body["original_shape"] == [90, 120] and body["detections"]
    assert client.post("/api/v1/predict", files=files, data={"model": "../x"}).status_code == 404
    assert client.post("/api/v1/predict", files={"file": ("a.png", b"junk")}, data={"model": "tiny"}).status_code == 415
    assert client.post("/api/v1/predict", files=files, data={"model": "tiny", "conf": "9"}).status_code == 422
    assert (
        client.post(
            "/api/v1/predict", files=files, data={"model": "tiny"}, headers={"origin": "http://evil.example"}
        ).status_code
        == 403
    )
    assert client.get("/health", headers={"host": "evil.example"}).status_code == 400
    with pytest.raises(ConfigError, match="token"):
        create_app([], local=False)
    remote = fastapi_testclient.TestClient(create_app([str(weights)], "cpu", local=False, token="s3cret"))
    assert remote.get("/api/v1/models").status_code == 401
    assert remote.get("/api/v1/models", headers={"authorization": "Bearer s3cret"}).status_code == 200


def test_cli_completion_scripts_and_colour_rules(capsys, monkeypatch):
    import shutil
    import subprocess

    from microdet.cli.main import color_enabled, main

    for shell in ("bash", "zsh", "fish", "powershell"):
        assert main(["completion", shell]) == 0
        text = capsys.readouterr().out
        assert "predict" in text and "precision" in text
        if shell == "bash" and shutil.which("bash"):
            probe = (
                text + 'COMP_WORDS=(microdet export --precision ""); COMP_CWORD=3; _microdet; echo "${COMPREPLY[@]}"\n'
            )
            assert subprocess.run(["bash", "-c", probe], capture_output=True, text=True).stdout.split() == [
                "fp32",
                "fp16",
                "int8",
            ]

    class Tty:
        def isatty(self):
            return True

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert color_enabled(Tty()) and not color_enabled(Tty(), no_color=True)
    assert not color_enabled(io.StringIO())  # pipes and files stay plain
    monkeypatch.setenv("NO_COLOR", "1")
    assert not color_enabled(Tty())
    monkeypatch.delenv("NO_COLOR")
    monkeypatch.setenv("TERM", "dumb")
    assert not color_enabled(Tty())
    # Errors are plain text when captured, and verbose diagnostics go to stderr only.
    assert main(["info", "model=missing.pt", "--verbose"]) == 3
    captured = capsys.readouterr()
    assert captured.out == "" and "\033[" not in captured.err and '"verbose": true' in captured.err
