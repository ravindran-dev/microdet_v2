"""Studio end-to-end in a real browser. Needs `playwright` and Chrome/Chromium; skipped otherwise."""

import json
import socket
import threading
import time

import cv2
import numpy as np
import pytest
import torch

from microdet import checkpoint
from microdet.models import build_model

sync_api = pytest.importorskip("playwright.sync_api")
uvicorn = pytest.importorskip("uvicorn")


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    from microdet.server.app import STATIC, create_app

    if not (STATIC / "index.html").is_file():
        pytest.skip("frontend not built")
    root = tmp_path_factory.mktemp("studio")
    torch.manual_seed(0)
    model = build_model("microdet-n", num_classes=2, input_size=(160, 160))
    with torch.no_grad():
        for conv in model.head.cls_heads:
            conv.bias.zero_()  # untrained, but scores near 0.5 so there are boxes to interact with
    checkpoint.atomic_save(checkpoint.pack(model, ["square", "disc"]), root / "demo.pt")
    (root / "nested").mkdir()
    checkpoint.atomic_save(checkpoint.pack(model, ["square", "disc"]), root / "nested/deep.pt")
    pytest.importorskip("onnxruntime")
    from microdet.export import export_onnx

    export_onnx(model, ["square", "disc"], root / "demo.onnx")
    cv2.imwrite(str(root / "photo.png"), np.random.default_rng(0).integers(0, 255, (240, 400, 3), np.uint8))
    writer = cv2.VideoWriter(str(root / "clip.webm"), cv2.VideoWriter_fourcc(*"VP80"), 10, (160, 120))
    for i in range(20):
        writer.write(np.full((120, 160, 3), i * 10, np.uint8))
    writer.release()
    (root / "broken.png").write_bytes(b"not an image")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app([], "cpu", workspace=root), port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", root
    server.should_exit = True
    thread.join(10)


def launch(playwright, *args):
    for options in ({"channel": "chrome"}, {}):
        try:
            return playwright.chromium.launch(args=list(args), **options)
        except sync_api.Error:
            continue
    pytest.skip("no Chrome or Chromium available")


def until(page, expression, seconds=15):
    """Poll from Python: wait_for_function needs eval, which the Content-Security-Policy forbids."""
    deadline = time.monotonic() + seconds
    while not page.evaluate(expression):
        assert time.monotonic() < deadline, expression
        time.sleep(0.1)


def watch(page):
    problems = []
    page.on("pageerror", lambda e: problems.append(str(e)))
    page.on(
        "console", lambda m: m.type == "error" and "Failed to load resource" not in m.text and problems.append(m.text)
    )
    return problems


def test_first_run_to_export(site, tmp_path):
    url, root = site
    expect = sync_api.expect
    with sync_api.sync_playwright() as p:
        browser = launch(p)
        page = browser.new_page(viewport={"width": 1280, "height": 800}, accept_downloads=True)
        problems = watch(page)
        page.goto(url)
        page.get_by_role("button", name="Open model zoo").click()
        page.get_by_label("Model file inside the workspace").fill("../outside.pt")
        page.get_by_role("button", name="Load", exact=True).click()
        expect(page.get_by_role("alert")).to_contain_text("workspace")
        page.get_by_label("Model file inside the workspace").fill("demo.pt")
        page.get_by_role("button", name="Load", exact=True).click()
        expect(page.get_by_role("heading", name="demo")).to_be_visible()

        page.get_by_role("link", name="Detect").click()
        chooser = page.locator("input[type=file]").first
        chooser.set_input_files(root / "broken.png")
        expect(page.get_by_role("alert")).to_contain_text("could not be decoded")
        chooser.set_input_files(root / "photo.png")
        expect(page.get_by_text("photo.png (400×240)")).to_be_visible()
        page.get_by_role("button", name="Run detection").click()
        expect(page.get_by_text("Detection complete.")).to_be_visible(timeout=30000)
        rows = page.get_by_role("region", name="Detections").locator("tbody tr")
        total = rows.count()
        assert total > 0

        # Overlay alignment: clicking the canvas where the fitted view puts a box selects a row containing that point.
        box = [float(v) for v in rows.first.locator("td").nth(2).inner_text().split(",")]
        canvas = page.locator("canvas.viewer")
        canvas.scroll_into_view_if_needed()
        size = canvas.bounding_box()
        scale = min(size["width"] / 400, size["height"] / 240)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        canvas.click(
            position={
                "x": (size["width"] - 400 * scale) / 2 + cx * scale,
                "y": (size["height"] - 240 * scale) / 2 + cy * scale,
            }
        )
        chosen = page.locator("tbody tr[aria-selected=true]")
        expect(chosen).to_have_count(1)
        x1, y1, x2, y2 = [float(v) for v in chosen.locator("td").nth(2).inner_text().split(",")]
        assert x1 - 1 <= cx <= x2 + 1 and y1 - 1 <= cy <= y2 + 1

        with page.expect_download() as download:
            page.get_by_role("button", name="JSON", exact=True).click()
        download.value.save_as(tmp_path / "out.json")
        exported = json.loads((tmp_path / "out.json").read_text())
        assert exported["original_shape"] == [240, 400] and len(exported["detections"]) == total

        # Raising the threshold filters without another request, ending in an honest empty state.
        requests = []
        page.on("request", lambda r: "predict" in r.url and requests.append(r))
        page.get_by_label("Confidence:").first.fill("0.95")
        expect(page.get_by_text("does not prove the image contains no objects")).to_be_visible()
        assert not requests

        # State survives navigation.
        page.get_by_role("link", name="Docs").click()
        page.get_by_role("link", name="Detect").click()
        expect(page.get_by_text("photo.png (400×240)")).to_be_visible()
        assert not problems, problems
        browser.close()


def ensure_model(page, url):
    page.goto(url + "/models")
    expect = sync_api.expect
    expect(page.get_by_role("heading", name="Loaded models")).to_be_visible()
    page.wait_for_load_state("networkidle")
    if page.get_by_role("heading", name="demo", exact=True).count() == 0:
        page.get_by_label("Model file inside the workspace").fill("demo.pt")
        page.get_by_role("button", name="Load", exact=True).click()
    expect(page.get_by_role("heading", name="demo", exact=True)).to_be_visible()


def test_video_and_camera_lifecycle(site):
    url, root = site
    expect = sync_api.expect
    with sync_api.sync_playwright() as p:
        browser = launch(p, "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream")
        context = browser.new_context()
        page = context.new_page()
        problems = watch(page)
        ensure_model(page, url)
        page.get_by_role("link", name="Detect").click()
        page.get_by_role("tab", name="Video").click()
        page.locator("input[accept='video/*']").set_input_files(root / "clip.webm")
        until(page, "document.querySelector('video').readyState >= 2")
        page.get_by_role("button", name="Run sampled preview").click()
        expect(page.get_by_text("State: completed")).to_be_visible(timeout=60000)
        expect(page.get_by_role("button", name="Export per-sample JSONL")).to_be_enabled()

        page.get_by_role("tab", name="Camera").click()
        expect(page.get_by_text("The camera is off.")).to_be_visible()
        page.evaluate("""() => { const real = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
            navigator.mediaDevices.getUserMedia = async c => (window.tracks = (await real(c))).valueOf(); }""")
        page.get_by_role("button", name="Start camera").click()
        expect(page.get_by_text("● LIVE")).to_be_visible(timeout=20000)
        expect(page.get_by_role("img", name="Camera frame with detections")).to_be_visible(timeout=30000)
        page.get_by_role("link", name="Docs").click()  # leaving the page must release the camera
        until(page, "window.tracks.getTracks().every(t => t.readyState === 'ended')")

        page.get_by_role("link", name="Detect").click()
        page.evaluate("""() => { navigator.mediaDevices.getUserMedia = async () => {
            throw new DOMException('no', 'NotAllowedError'); }; }""")
        page.get_by_role("button", name="Start camera").click()
        expect(page.get_by_role("alert")).to_contain_text("permission was denied")
        assert not problems, problems
        browser.close()


def test_tool_pages_and_responsive_widths(site):
    url, _ = site
    expect = sync_api.expect
    with sync_api.sync_playwright() as p:
        browser = launch(p)
        page = browser.new_page()
        problems = watch(page)
        ensure_model(page, url)
        page.goto(url + "/benchmarks")
        page.get_by_role("link", name="Models").click()
        page.get_by_label("Model file inside the workspace").fill("nested/deep.pt")
        page.get_by_role("button", name="Load", exact=True).click()
        expect(page.get_by_role("heading", name="deep", exact=True)).to_be_visible()
        page.get_by_role("combobox", name="Model").first.select_option("deep")
        page.get_by_role("link", name="Benchmarks").click()
        expect(page.get_by_label("Model file *")).to_have_value("nested/deep.pt")
        page.get_by_label("Timed runs").fill("3")
        page.get_by_label("Warmup runs").fill("1")
        page.get_by_role("button", name="Start").click()
        expect(page.get_by_text("completed").first).to_be_visible(timeout=60000)
        expect(page.get_by_role("region", name="Comparison")).to_be_visible(timeout=15000)
        for width in (360, 768, 1280, 1920):
            page.set_viewport_size({"width": width, "height": 800})
            for route in (
                "",
                "detect",
                "models",
                "datasets",
                "train",
                "validate",
                "benchmarks",
                "export",
                "settings",
                "docs",
            ):
                page.goto(f"{url}/{route}")
                page.wait_for_load_state("networkidle")
                overflow = page.evaluate(
                    "(() => { const m = document.querySelector('main');"
                    " return Math.max(m.scrollWidth - m.clientWidth,"
                    " document.documentElement.scrollWidth - innerWidth); })()"
                )
                assert overflow <= 1, (width, route, overflow)
        page.set_viewport_size({"width": 360, "height": 800})
        page.get_by_role("button", name="Toggle navigation").click()
        expect(page.get_by_role("link", name="Models")).to_be_visible()
        # Every control has an accessible name.
        unnamed = page.evaluate("""[...document.querySelectorAll('input,select,button')].filter(e =>
            !(e.labels?.length || e.getAttribute('aria-label') || e.textContent.trim())).map(e => e.outerHTML)""")
        assert not unnamed, unnamed
        assert not problems, problems
        browser.close()


def test_browser_local_inference_matches_the_server(site, tmp_path):
    """Same model and image: ONNX Runtime Web in the browser vs PyTorch on the server, with no upload."""
    url, root = site
    expect = sync_api.expect
    with sync_api.sync_playwright() as p:
        browser = launch(p)
        page = browser.new_page(viewport={"width": 1280, "height": 900}, accept_downloads=True)
        problems = watch(page)
        ensure_model(page, url)
        page.get_by_role("link", name="Detect").click()
        page.locator("#image-input").set_input_files(root / "photo.png")

        def run(name):
            page.get_by_role("button", name="Run detection").click()
            expect(page.get_by_text("Detection complete.")).to_be_visible(timeout=60000)
            page.get_by_label("Confidence:").first.fill("0.05")
            with page.expect_download() as download:
                page.get_by_role("button", name="JSON", exact=True).click()
            download.value.save_as(tmp_path / f"{name}.json")
            return json.loads((tmp_path / f"{name}.json").read_text())

        server = run("server")
        page.get_by_role("button", name="This browser").click()
        page.locator("#browser-model-input").set_input_files([root / "demo.onnx", root / "demo.json"])
        expect(page.get_by_text("matches manifest")).to_be_visible(timeout=60000)
        uploads = []
        page.on("request", lambda r: "/api/v1/predict" in r.url and uploads.append(r))
        local = run("browser")
        assert not uploads, "browser-local inference must not upload the image"
        assert local["backend"] == "onnxruntime-web" and local["device"] in ("webgpu", "wasm")
        assert local["original_shape"] == server["original_shape"] == [240, 400]

        def key(d):
            return (d["class_id"], *(round(v) for v in d["xyxy_original_pixels"]), -d["score"])

        a, b = sorted(server["detections"], key=key), sorted(local["detections"], key=key)
        assert len(a) == len(b) > 10
        for x, y in zip(a, b):
            assert x["class_id"] == y["class_id"]
            assert abs(x["score"] - y["score"]) < 1e-4
            assert max(abs(u - v) for u, v in zip(x["xyxy_original_pixels"], y["xyxy_original_pixels"])) < 0.05

        # A model whose checksum does not match its manifest is refused.
        bad = tmp_path / "demo.json"
        bad.write_text(json.dumps({**json.loads((root / "demo.json").read_text()), "sha256": "0" * 64}))
        page.locator("#browser-model-input").set_input_files([root / "demo.onnx", bad])
        expect(page.get_by_role("alert")).to_contain_text("does not match the checksum")
        assert not problems, problems
        browser.close()
