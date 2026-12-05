"""Studio tool API: workspace confinement, job lifecycle, datasets."""

import shutil
import time

import pytest
from conftest import make_coco

fastapi_testclient = pytest.importorskip("fastapi.testclient")

from microdet.server.app import create_app  # noqa: E402


@pytest.fixture
def workspace(tmp_path, weights):
    make_coco(tmp_path / "ws/train", seed=1)
    make_coco(tmp_path / "ws/val", count=4, seed=2)
    (tmp_path / "ws/data.yaml").write_text(
        "train: {images: train, annotations: train/annotations.json}\n"
        "val: {images: val, annotations: val/annotations.json}\n"
    )
    shutil.copy(weights, tmp_path / "ws/tiny.pt")
    return tmp_path / "ws"


@pytest.fixture
def client(workspace):
    with fastapi_testclient.TestClient(create_app([], "cpu", workspace=workspace)) as c:
        yield c


def finish(client, job_id, seconds=90):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        if job["status"] in ("succeeded", "failed", "cancelled", "interrupted"):
            return job
        time.sleep(0.2)
    raise AssertionError("job did not finish")


def start(client, kind, **values):
    response = client.post("/api/v1/jobs", json={"type": kind, "values": values})
    assert response.status_code == 202, response.text
    return response.json()["id"]


def test_load_unload_and_confinement(client, workspace, weights):
    assert client.get("/ready").status_code == 503
    for bad in ("../x.pt", str(weights), "/etc/passwd"):
        response = client.post("/api/v1/models/load", json={"path": bad})
        assert response.status_code == 422 and "workspace" in response.json()["detail"]
    model = client.post("/api/v1/models/load", json={"path": "tiny.pt"}).json()
    assert model["id"] == "tiny" and len(model["sha256"]) == 64
    assert client.delete("/api/v1/models/tiny").status_code == 200
    assert (workspace / "tiny.pt").is_file()
    for request in (
        {"type": "export", "values": {"model": "../../secret.pt"}},
        {"type": "train", "values": {"data": "data.yaml", "output": "/tmp/elsewhere"}},
        {"type": "shell", "values": {}},
        {"type": "export", "values": {"model": "tiny.pt", "debug": "1"}},
    ):
        assert client.post("/api/v1/jobs", json=request).status_code == 422, request
    outside = client.post("/api/v1/jobs", json={"type": "export", "values": {}, "extra": 1})
    assert outside.status_code == 422


def test_model_file_is_reusable_by_tools(client, workspace, weights):
    (workspace / "runs/w").mkdir(parents=True)
    shutil.copy(weights, workspace / "runs/w/best.pt")
    model = client.post("/api/v1/models/load", json={"path": "runs/w/best.pt"}).json()
    assert model["file"] == "runs/w/best.pt"
    outside = create_app([str(weights)], "cpu", workspace=workspace)
    with fastapi_testclient.TestClient(outside) as c:
        assert c.get("/api/v1/models").json()["models"][0]["file"] == weights.name


def test_export_job_and_artifacts(client):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    job = finish(client, start(client, "export", model="tiny.pt"))
    assert job["status"] == "succeeded", job["error"]
    assert job["artifacts"] == ["tiny.onnx", "tiny.json"] and job["tables"]
    assert client.get(f"/api/v1/jobs/{job['id']}/files/tiny.json").json()["parity"]["passed"]
    assert client.get(f"/api/v1/jobs/{job['id']}/files/data.yaml").status_code == 404


def test_cancel_running_and_queued_jobs(client, workspace):
    values = dict(data="data.yaml", epochs="5000", imgsz="160", batch="4", device="cpu")
    first = start(client, "train", **values, output="runs/a")
    second = start(client, "train", **values, output="runs/b")
    assert client.post(f"/api/v1/jobs/{second}/cancel").json()["status"] == "cancelled"
    deadline = time.monotonic() + 30
    while client.get(f"/api/v1/jobs/{first}").json()["status"] != "running":
        assert time.monotonic() < deadline
        time.sleep(0.1)
    assert client.post(f"/api/v1/jobs/{first}/cancel").json()["status"] in ("cancelling", "cancelled")
    assert finish(client, first, 40)["status"] == "cancelled"
    assert not (workspace / "runs/b").exists()


def test_failed_job_hides_the_workspace_path(client, workspace):
    job = finish(client, start(client, "export", model="missing.pt"))
    assert job["status"] == "failed" and "missing.pt" in job["error"]
    assert str(workspace) not in str(job)


def test_dataset_browser(client):
    summary = client.get("/api/v1/dataset", params={"path": "data.yaml"}).json()
    assert summary["names"] == ["square", "disc"] and summary["splits"]["val"]["images"] == 4
    assert sum(h["count"] for h in summary["histogram"]) == 16
    preview = client.get("/api/v1/dataset/preview", params={"path": "data.yaml", "split": "val", "index": 1})
    assert preview.headers["content-type"] == "image/jpeg"
    assert client.get("/api/v1/dataset", params={"path": "../data.yaml"}).status_code == 422
    assert client.get("/api/v1/dataset/preview", params={"path": "data.yaml", "index": 99}).status_code == 404
    job = finish(client, start(client, "dataset_validate", data="data.yaml"))
    assert job["status"] == "succeeded", job["error"]


def test_remote_mode_disables_file_tools(workspace):
    app = create_app([str(workspace / "tiny.pt")], "cpu", local=False, token="t", workspace=workspace)
    with fastapi_testclient.TestClient(app) as remote:
        auth = {"authorization": "Bearer t"}
        assert remote.get("/api/v1/overview", headers=auth).json()["tools"] is False
        for url in ("/api/v1/jobs", "/api/v1/tools", "/api/v1/dataset?path=data.yaml"):
            assert remote.get(url, headers=auth).status_code == 403
        assert remote.post("/api/v1/models/load", json={"path": "tiny.pt"}, headers=auth).status_code == 403
