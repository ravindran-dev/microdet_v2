"""``microdet tui``: keyboard-first workspace over the CLI."""

import json
from importlib.resources import files

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widgets import (
    Button,
    ContentSwitcher,
    DataTable,
    Footer,
    Input,
    Label,
    ListItem,
    ListView,
    RichLog,
    Select,
    Static,
)

from .. import __version__
from ..errors import ConfigError
from ..forms import BY_KEY, PANELS, build_args, tables
from ..jobs import FINISHED, SUCCEEDED, Job, command_line
from ..registry import cache_dir
from . import settings

TOKENS = json.loads(files("microdet").joinpath("tokens.json").read_text(encoding="utf-8"))


def _variables(t):
    """Token colours that Textual's own theme fields do not cover."""
    return {"muted": t["muted"], "line": t["border"], "raised": t["raised"], "on-accent": t["onAccent"]}


def _theme(name, mode):
    t = TOKENS[mode]
    return Theme(
        name=name,
        primary=t["accent"],
        accent=t["accent"],
        background=t["canvas"],
        surface=t["surface"],
        panel=t["raised"],
        foreground=t["text"],
        success=t["success"],
        warning=t["warning"],
        error=t["error"],
        dark=mode == "dark",
        variables={
            **_variables(t),
            "block-cursor-background": t["accent"],
            "block-cursor-foreground": t["onAccent"],
            "block-cursor-blurred-background": t["raised"],
            "block-cursor-blurred-foreground": t["accent"],
            "footer-background": t["surface"],
            "scrollbar": t["border"],
            "scrollbar-hover": t["muted"],
            "scrollbar-active": t["accent"],
            "scrollbar-background": t["surface"],
            "scrollbar-background-hover": t["surface"],
            "scrollbar-background-active": t["surface"],
            "scrollbar-corner-color": t["surface"],
            "footer-key-foreground": t["accent"],
            "input-selection-background": f"{t['accent']} 35%",
        },
    )


# The same design tokens as Studio.
DARK = _theme("microdet", "dark")
LIGHT = _theme("microdet-light", "light")

NAV_ICONS = {
    "predict": "⌖",
    "models": "▦",
    "train": "↻",
    "validate": "✓",
    "benchmark": "◔",
    "export": "⇥",
    "doctor": "✚",
    "settings": "≡",
}

STATUS = {
    "idle": "· ready",
    "queued": "… queued",
    "running": "▶ running",
    "cancelling": "… cancelling",
    "cancelled": "■ cancelled",
    "succeeded": "✔ completed",
    "failed": "✘ failed",
    "interrupted": "! interrupted",
}

HELP = """\
Tab / Shift+Tab   move focus
Up / Down, Enter  choose a workspace or option
Ctrl+R            run the current form
Ctrl+C            cancel the running job (or quit when idle)
/ or Ctrl+P       search commands and workspaces
Ctrl+T            switch dark / light theme
? or F1           this help
Esc               close dialogs / return to navigation
q                 quit (asks first if a job is running)
"""


class HelpScreen(ModalScreen):
    BINDINGS = [Binding("escape,q,question_mark", "dismiss", "Close")]

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label("Keyboard help", classes="title")
            yield Static(HELP)
            yield Button("Close", id="close")

    @on(Button.Pressed)
    def close(self):
        self.dismiss()


class ConfirmQuit(ModalScreen[bool]):
    BINDINGS = [Binding("escape", "dismiss(False)", "Stay")]

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label("A job is still running. Cancel it and quit?", classes="title")
            with Horizontal(classes="buttons"):
                yield Button("Keep running", id="stay", variant="primary")
                yield Button("Cancel job and quit", id="leave", variant="error")

    @on(Button.Pressed)
    def answer(self, event):
        self.dismiss(event.button.id == "leave")


class Confirm(ModalScreen[bool]):
    BINDINGS = [Binding("escape", "dismiss(False)", "No")]

    def __init__(self, question):
        super().__init__()
        self.question = question

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label(self.question, classes="title")
            with Horizontal(classes="buttons"):
                yield Button("No", id="no", variant="primary", compact=True)
                yield Button("Yes, delete", id="yes", variant="error", compact=True)

    @on(Button.Pressed)
    def answer(self, event):
        self.dismiss(event.button.id == "yes")


class MicroDetApp(App):
    TITLE = "MICRODET / TUI"
    CSS = """
    Screen { background: $background; }
    #topbar { height: 2; padding: 0 1; background: $surface; border-bottom: solid $line; }
    #topbar Static { width: auto; margin-right: 2; }
    #brand { text-style: bold; }
    .pill { background: $raised; color: $muted; padding: 0 1; }
    #body { height: 1fr; }
    #nav { width: 20; background: $surface; border-right: solid $line; padding: 1 1; }
    #nav > ListItem { background: transparent; color: $muted; padding: 0 1; margin-bottom: 1; }
    #nav > ListItem.-highlight { background: $accent; color: $on-accent; text-style: bold; }
    #nav > #nav-settings { height: 3; border-top: solid $line; padding-top: 1; }
    #nav > #nav-settings.-highlight { background: $accent; }
    #workspace { width: 1fr; padding: 0 1; }
    #inspector { width: 38; padding: 0 1 0 0; }
    .title { text-style: bold; margin: 1 0 0 0; }
    .about { color: $muted; margin-bottom: 1; }
    .card { height: auto; background: $surface; border: round $line; border-title-color: $foreground;
            border-title-style: bold; padding: 0 1; }
    .card:focus-within { border: round $accent; }
    .row { height: 1; margin-bottom: 1; }
    .row Label { width: 24; color: $muted; }
    .row Input, .row Select { width: 1fr; }
    Input.-textual-compact { background: $background; padding: 0 1; }
    Select.-textual-compact > SelectCurrent { background: $background; }
    ContentSwitcher { height: auto; max-height: 55%; }
    ContentSwitcher > VerticalScroll { height: auto; max-height: 100%; }
    .buttons { height: 1; margin: 1 0; }
    .buttons Button { margin-right: 2; min-width: 12; background: $raised; color: $foreground; }
    .buttons Button.-primary { background: $accent; color: $on-accent; text-style: bold; }
    .buttons Button.-error { background: $error; color: $background; }
    .buttons Button:focus { text-style: bold reverse; }
    .buttons Button:disabled { color: $muted; background: $surface; }
    #results-card { height: 1fr; }
    #results { height: 1fr; }
    #results DataTable { height: auto; max-height: 16; margin-bottom: 1; background: $surface; }
    #empty { color: $muted; content-align: center middle; height: 3; }
    .tiles { height: 4; margin-bottom: 1; }
    .tile { width: 1fr; height: 4; border: round $line; background: $background; padding: 0 1; margin-right: 1; }
    #log-card { height: 8; }
    #log { height: 1fr; background: $surface; color: $muted; }
    #inspector .card { margin-top: 1; }
    #status.succeeded { color: $success; }
    #status.failed { color: $error; }
    #status.running, #status.queued { color: $accent; }
    #status.cancelling, #status.cancelled, #status.interrupted { color: $warning; }
    #dialog { width: 64; height: auto; background: $surface; border: round $accent; padding: 1 2; }
    ModalScreen { align: center middle; }
    .narrow #inspector { display: none; }
    .narrow #runtime { display: none; }
    .tiny #nav { width: 15; padding: 1 0; }
    .tiny #mode { display: none; }
    .tiny .row { height: 2; layout: vertical; margin-bottom: 0; }
    .tiny .row Label { width: 100%; height: 1; }
    .short #log-card { display: none; }
    .short #nav > ListItem { margin-bottom: 0; }
    .short .buttons { margin: 0; }
    .short .about { display: none; }
    """
    BINDINGS = [
        Binding("ctrl+r", "run", "Run", priority=True),
        Binding("ctrl+c", "interrupt", "Cancel/Quit", priority=True),
        Binding("slash", "command_palette", "Search"),
        Binding("question_mark,f1", "help", "Help", key_display="?"),
        Binding("ctrl+t", "toggle_theme", "Theme"),
        Binding("escape", "focus_nav", "Nav", show=False),
        Binding("q", "leave", "Quit"),
    ]

    def __init__(self, values=None):
        super().__init__()
        self.values = settings.load()
        for key, data in (values or {}).items():
            self.values.setdefault(key, {}).update(data)
        self.job = None
        self.current = PANELS[0].key

    def get_theme_variable_defaults(self):
        return _variables(TOKENS["dark"])  # so built-in themes picked from the palette still resolve

    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar"):
            yield Static("[$accent]▣[/]  MICRODET / TUI", id="brand")
            yield Static(f"local · v{__version__}", id="mode", classes="pill", markup=False)
            yield Static("", id="model", classes="pill", markup=False)
            yield Static("", id="runtime", classes="pill", markup=False)
        with Horizontal(id="body"):
            yield ListView(
                *(self._nav_item(p.key, p.title) for p in PANELS),
                self._nav_item("settings", "Settings"),
                id="nav",
            )
            with Vertical(id="workspace"):
                with ContentSwitcher(initial=f"panel-{self.current}", id="switcher"):
                    for panel in PANELS:
                        yield self._form(panel)
                    yield VerticalScroll(
                        Label("Settings", classes="title"),
                        Static("Saved form values and the model cache.", classes="about"),
                        self._card(
                            "Storage",
                            Static(
                                f"Form values are saved in {settings.settings_path()}\n"
                                f"Downloaded models are cached in {cache_dir()}\n"
                                "No images, thumbnails or results are stored by this interface.",
                                markup=False,
                            ),
                        ),
                        Horizontal(
                            Button("Reset all settings", id="reset-settings", compact=True),
                            Button("Clear model cache", id="clear-cache", compact=True),
                            classes="buttons",
                        ),
                        id="panel-settings",
                    )
                with Horizontal(classes="buttons"):
                    yield Button("▶ Run", id="run", variant="primary", compact=True)
                    yield Button("Cancel", id="cancel", disabled=True, compact=True)
                    yield Button("Reset form", id="reset", compact=True)
                yield self._card(
                    "Results",
                    VerticalScroll(
                        Static("Nothing has been run yet. Fill the form and press Ctrl+R.", id="empty"), id="results"
                    ),
                    id="results-card",
                )
                yield self._card(
                    "Log", RichLog(id="log", max_lines=500, wrap=True, markup=False, min_width=20), id="log-card"
                )
            with VerticalScroll(id="inspector"):
                yield self._card("Status", Static(STATUS["idle"], id="status", markup=False))
                yield self._card("CLI equivalent", Static("", id="command", markup=False))
                yield self._card("Timing", Static("not measured yet", id="timing", markup=False))
                yield self._card("Notes", Static("none", id="notes", markup=False))
        yield Footer()

    @staticmethod
    def _nav_item(key, title):
        return ListItem(Label(f"{NAV_ICONS.get(key, '·')}  {title}"), id=f"nav-{key}")

    @staticmethod
    def _card(title, *children, **kwargs):
        card = Vertical(*children, classes="card", **kwargs)
        card.border_title = title
        return card

    def _form(self, panel):
        saved = self.values.get(panel.key, {})
        rows = []
        for f in panel.fields:
            value = str(saved.get(f.key, f.default))
            if f.choices:
                widget = Select(
                    [(c, c) for c in f.choices],
                    value=value if value in f.choices else f.default,
                    allow_blank=False,
                    compact=True,
                    id=f"f-{panel.key}-{f.key}",
                )
            else:
                widget = Input(value=value, placeholder=f.hint, compact=True, id=f"f-{panel.key}-{f.key}")
            rows.append(Horizontal(Label(f.label + (" *" if f.required else "")), widget, classes="row"))
        children = [Label(panel.title, classes="title"), Static(panel.about, classes="about")]
        if rows:
            children.append(self._card("Inputs", *rows))
        return VerticalScroll(*children, id=f"panel-{panel.key}")

    def on_mount(self):
        self.register_theme(DARK)
        self.register_theme(LIGHT)
        self.theme = "microdet"
        self._refresh_command()
        self.query_one("#nav").focus()

    def on_resize(self, event):
        self.set_class(event.size.width < 110, "narrow")
        self.set_class(event.size.width < 80, "tiny")
        self.set_class(event.size.height < 36, "short")

    def form_values(self, key=None) -> dict:
        panel = BY_KEY.get(key or self.current)
        if panel is None:
            return {}
        out = {}
        for f in panel.fields:
            value = self.query_one(f"#f-{panel.key}-{f.key}").value
            out[f.key] = value if isinstance(value, str) else ""
        return out

    def _refresh_command(self):
        values = self.form_values()
        if self.current not in BY_KEY:
            text = "(no command)"
        else:
            try:
                text = command_line(build_args(BY_KEY[self.current], values))
            except ConfigError as exc:
                text = f"({exc})"
        self.query_one("#command", Static).update(text)
        model = (values.get("model") or "").rsplit("/", 1)[-1]
        self.query_one("#model", Static).update(f"model {model or 'none'}")
        self.query_one("#runtime", Static).update(f"device {values.get('device') or 'auto'}")
        self.query_one("#run", Button).disabled = self.busy or self.current not in BY_KEY
        self.query_one("#reset", Button).disabled = self.current not in BY_KEY

    @on(ListView.Highlighted, "#nav")
    def switch(self, event):
        if event.item is None:
            return
        self.current = event.item.id.removeprefix("nav-")
        self.query_one("#switcher", ContentSwitcher).current = f"panel-{self.current}"
        self._refresh_command()

    @on(Input.Changed)
    @on(Select.Changed)
    def changed(self):
        if self.is_mounted:
            self._refresh_command()

    @on(Input.Submitted)
    def submitted(self):
        self.action_run()

    @on(Button.Pressed, "#run")
    def run_pressed(self):
        self.action_run()

    @on(Button.Pressed, "#cancel")
    def cancel_pressed(self):
        self.action_cancel()

    @on(Button.Pressed, "#reset-settings")
    def reset_settings(self):
        settings.reset()
        self.values = {}
        for panel in PANELS:
            for f in panel.fields:
                self.query_one(f"#f-{panel.key}-{f.key}").value = f.default
        self.notify("Settings reset to defaults")

    @on(Button.Pressed, "#clear-cache")
    def clear_cache(self):
        files = list((cache_dir() / "models").glob("*.p*"))
        if not files:
            self.notify("The model cache is empty")
            return

        def decide(yes):
            if yes:
                for path in files:
                    path.unlink(missing_ok=True)
                self.notify(f"Removed {len(files)} cached file(s)")

        self.push_screen(Confirm(f"Delete {len(files)} cached model file(s)?"), decide)

    @on(Button.Pressed, "#reset")
    def reset_pressed(self):
        for f in BY_KEY[self.current].fields:
            self.query_one(f"#f-{self.current}-{f.key}").value = f.default
        self.values.pop(self.current, None)
        settings.save(self.values)

    @property
    def busy(self):
        return self.job is not None and self.job.status not in FINISHED

    def _set_status(self, status, detail=""):
        widget = self.query_one("#status", Static)
        widget.update(f"{STATUS[status]}{'  ' + detail if detail else ''}")
        widget.set_classes(status)

    def action_run(self):
        if self.busy:
            self.notify("A job is already running. Cancel it first.", severity="warning")
            return
        key = self.current
        if key not in BY_KEY:
            return
        values = self.form_values()
        try:
            args = build_args(BY_KEY[key], values)
        except ConfigError as exc:
            self.notify(str(exc), title="Check the form", severity="error", markup=False)
            return
        self.values[key] = values
        settings.save(self.values)
        self.job = Job(args)
        self.query_one("#run", Button).disabled = True
        self.query_one("#cancel", Button).disabled = False
        self.query_one("#results").remove_children()
        self.query_one("#notes", Static).update("none")
        self._log(f"$ {command_line(args)}")
        self._set_status("running", BY_KEY[key].title)
        self._execute(self.job, key)

    def _log(self, text):
        log = self.query_one("#log", RichLog)
        follow = log.is_vertical_scroll_end  # do not yank the view while the user reads history
        log.write(text, scroll_end=follow)

    @work(exclusive=True)
    async def _execute(self, job, key):
        await job.run(on_line=self._log)
        detail = f"{job.seconds:.1f}s"
        self._set_status(job.status, detail)
        self.query_one("#run", Button).disabled = False
        self.query_one("#cancel", Button).disabled = True
        results = self.query_one("#results")
        if job.status == SUCCEEDED or (job.result and job.exit_code == 5):
            if key == "predict":
                timing = job.result.get("mean_timing_ms") or {}
                tiles = [("Detections", str(sum(job.result["counts"].values())))]
                tiles += [
                    (name.title(), f"{timing[name]:.1f} ms") for name in ("forward", "postprocess") if name in timing
                ]
                await results.mount(
                    Horizontal(
                        *(Static(f"[$muted]{label}[/]\n[b]{value}[/]", classes="tile") for label, value in tiles),
                        classes="tiles",
                    )
                )
            for title, columns, rows in tables(key, job.result):
                table = DataTable(zebra_stripes=True, cursor_type="row")
                await results.mount(Label(title, classes="title"), table)
                table.add_columns(*columns)
                table.add_rows(rows)
            if key == "predict" and not job.result["counts"]:
                await results.mount(
                    Static(
                        "No detections above the confidence threshold. That does not prove the image has no objects.",
                        markup=False,
                    )
                )
        if job.status == SUCCEEDED and job.result:
            timing = job.result.get("mean_timing_ms") or {}
            text = "\n".join(f"{k}: {v:.1f} ms" for k, v in timing.items())
            self.query_one("#timing", Static).update(text or f"total {detail} (includes model start-up)")
        elif job.status in ("failed", "interrupted"):
            await results.mount(Static(f"Failed: {job.error}", markup=False, classes="title"))
            self.query_one("#notes", Static).update(job.error or "")
        self._log(f"{job.status} after {detail}")

    def action_cancel(self):
        if self.busy:
            self.job.cancel()
            self._set_status("cancelling", "waiting for the process to exit")
            self.query_one("#cancel", Button).disabled = True

    def action_interrupt(self):
        if self.busy:
            self.action_cancel()
        else:
            self.exit()

    def action_leave(self):
        if not self.busy:
            self.exit()
            return

        def decide(leave):
            if leave:
                self._quit_after_cancel()

        self.push_screen(ConfirmQuit(), decide)

    @work
    async def _quit_after_cancel(self):
        import asyncio

        self.action_cancel()
        while self.busy:
            await asyncio.sleep(0.1)
        self.exit()

    def on_unmount(self):
        if self.busy:
            self.job.kill()  # never leave an orphaned training process behind

    def action_help(self):
        self.push_screen(HelpScreen())

    def action_focus_nav(self):
        self.query_one("#nav").focus()

    def action_toggle_theme(self):
        self.theme = "microdet-light" if self.theme == "microdet" else "microdet"


def run(values=None) -> int:
    MicroDetApp(values).run()
    return 0
