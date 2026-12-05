import asyncio
import sys
import time

import pytest

from microdet.cli.main import main
from microdet.errors import ConfigError
from microdet.jobs import CANCELLED, FAILED, INTERRUPTED, SUCCEEDED, Job
from microdet.tui.panels import BY_KEY, build_args


def test_forms_become_cli_arguments():
    panel = BY_KEY["predict"]
    args = build_args(panel, {"model": "m.pt", "source": "-odd name.jpg", "conf": "0.5"})
    assert args == ["predict", "--model=m.pt", "--source=-odd name.jpg", "--conf=0.5"]
    with pytest.raises(ConfigError, match="Source is required"):
        build_args(panel, {"model": "m.pt"})
    with pytest.raises(ConfigError, match="number"):
        build_args(panel, {"model": "m", "source": "s", "conf": "high"})
    assert build_args(BY_KEY["models"], {"action": "list"}) == ["models", "list"]
    with pytest.raises(ConfigError, match="model id"):
        build_args(BY_KEY["models"], {"action": "verify"})


def test_job_success_and_failure():
    ok = asyncio.run(Job(["version"]).run())
    assert ok.status == SUCCEEDED and "version" in ok.result
    lines = []
    bad = asyncio.run(Job(["info", "--model=missing.pt"]).run(lines.append))
    assert bad.status == FAILED and bad.exit_code == 3 and "missing.pt" in bad.error and lines


@pytest.mark.parametrize("stubborn", [False, True])
def test_job_cancel_waits_for_the_process_to_exit(stubborn):
    code = "import signal,sys,time\n"
    if stubborn:
        code += "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
    else:
        code += "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
    code += "print('up', file=sys.stderr, flush=True)\ntime.sleep(60)\n"
    if sys.platform == "win32":
        pytest.skip("POSIX signal semantics")

    async def scenario():
        job = Job([], grace=1.0)
        started = asyncio.Event()
        task = asyncio.create_task(job.run(lambda line: started.set(), argv_prefix=[sys.executable, "-c", code]))
        await started.wait()
        job.cancel()
        assert job.status == "cancelling"
        await task
        return job

    begin = time.monotonic()
    job = asyncio.run(scenario())
    assert job.status == CANCELLED and job._process.returncode is not None
    assert time.monotonic() - begin < 20


def test_tui_refuses_non_interactive_use(capsys):
    assert main(["tui"]) == 2
    assert "interactive terminal" in capsys.readouterr().err


async def wait_until(pilot, condition, seconds=60):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        await pilot.pause(0.1)


def test_tui_runs_real_detection_by_keyboard(weights, image_file, tmp_path, monkeypatch):
    pytest.importorskip("textual")
    from textual.widgets import DataTable

    from microdet.tui.app import HelpScreen, MicroDetApp

    monkeypatch.setenv("MICRODET_CONFIG", str(tmp_path / "tui.json"))
    values = {
        "predict": {
            "model": str(weights),
            "source": str(image_file),
            "conf": "0",
            "device": "cpu",
            "output": str(tmp_path / "out"),
        }
    }

    async def scenario():
        app = MicroDetApp(values)
        async with app.run_test(size=(130, 44)) as pilot:
            assert "predict" in str(app.query_one("#command").render())
            await pilot.press("question_mark")
            assert isinstance(app.screen, HelpScreen)
            await pilot.press("escape")
            await pilot.press("ctrl+r")
            await wait_until(pilot, lambda: app.job is not None and not app.busy)
            assert app.job.status == SUCCEEDED, app.job.error
            await wait_until(pilot, lambda: len(app.query(DataTable)) >= 3, 10)
            await pilot.press("down", "down")
            assert app.current == "train"
            await pilot.press("ctrl+r")  # missing dataset: no job is started
            assert app.job.args[0] == "predict"
            await pilot.resize_terminal(70, 30)
            await pilot.pause()
            assert app.has_class("tiny") and not app.query_one("#inspector").display
            await pilot.press("q")
        assert (tmp_path / "out/detections.json").is_file() and (tmp_path / "tui.json").is_file()

    asyncio.run(scenario())


def test_tui_cancel_and_confirm_quit(tmp_path, monkeypatch, dataset):
    pytest.importorskip("textual")
    from microdet.tui.app import ConfirmQuit, MicroDetApp

    monkeypatch.setenv("MICRODET_CONFIG", str(tmp_path / "tui.json"))
    values = {
        "train": {
            "data": str(dataset),
            "epochs": "5000",
            "imgsz": "160",
            "batch": "4",
            "device": "cpu",
            "output": str(tmp_path / "run"),
        }
    }

    async def scenario():
        app = MicroDetApp(values)
        async with app.run_test(size=(130, 44)) as pilot:
            await pilot.press("down", "down", "ctrl+r")
            await wait_until(pilot, lambda: app.job is not None and app.job.status == "running", 20)
            await pilot.press("escape", "q")
            await wait_until(pilot, lambda: isinstance(app.screen, ConfirmQuit), 5)
            await pilot.press("escape")
            assert app.busy
            await pilot.press("ctrl+c")
            await wait_until(pilot, lambda: not app.busy, 30)
            assert app.job.status == CANCELLED

    asyncio.run(scenario())


def test_externally_killed_job_is_reported_interrupted():
    if sys.platform == "win32":
        pytest.skip("POSIX signal semantics")
    code = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"
    job = asyncio.run(Job([]).run(argv_prefix=[sys.executable, "-c", code]))
    assert job.status == INTERRUPTED


def test_tui_settings_workspace(tmp_path, monkeypatch):
    pytest.importorskip("textual")
    from textual.widgets import Button

    from microdet.tui.app import Confirm, MicroDetApp

    monkeypatch.setenv("MICRODET_CONFIG", str(tmp_path / "tui.json"))
    monkeypatch.setenv("MICRODET_CACHE", str(tmp_path / "cache"))
    cached = tmp_path / "cache" / "models" / "x.pt"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"x")

    async def scenario():
        app = MicroDetApp()
        async with app.run_test(size=(130, 44)) as pilot:
            await pilot.press(*["down"] * 7)
            assert app.current == "settings" and app.query_one("#run", Button).disabled
            await pilot.press("ctrl+r")
            assert app.job is None
            await pilot.click("#clear-cache")
            assert isinstance(app.screen, Confirm)
            await pilot.press("escape")
            assert cached.exists()
            await pilot.click("#clear-cache")
            await pilot.click("#yes")
            await pilot.pause()
            assert not cached.exists()

    asyncio.run(scenario())
