import { type ReactNode, useCallback, useEffect, useState } from "react";
import tokens from "../../../src/microdet/tokens.json";
import { api, ApiError, tokenStore } from "./lib/api.ts";
import type { Job, Model, Overview } from "./lib/types.ts";
import { Icon, Logo } from "./icons.tsx";
import { ErrorPanel, Field, PageHeader } from "./components.tsx";
import { type Runtime, StudioContext } from "./state.ts";
import { useBrowserRuntime } from "./lib/browser.ts";
import { Detect } from "./features/detect.tsx";
import { Datasets } from "./features/datasets.tsx";
import { Benchmarks, ExportPage, Train, Validate } from "./features/jobs.tsx";
import { Models } from "./features/models.tsx";
import { Home } from "./features/overview.tsx";
import { Docs, Settings } from "./features/settings.tsx";

const NAV: [string, string, string][] = [
  ["/", "Overview", "home"], ["/detect", "Detect", "detect"], ["/models", "Models", "models"], ["/datasets", "Datasets", "datasets"],
  ["/train", "Train", "train"], ["/validate", "Validate", "validate"], ["/benchmarks", "Benchmarks", "benchmark"],
  ["/export", "Export", "export"], ["/settings", "Settings", "settings"], ["/docs", "Docs", "docs"],
];
// Pages stay mounted once visited, so unfinished forms and loaded media survive navigation.
const PAGES: Record<string, () => ReactNode> = {
  "/": Home, "/detect": Detect, "/models": Models, "/datasets": Datasets, "/train": Train, "/validate": Validate,
  "/benchmarks": Benchmarks, "/export": ExportPage, "/settings": Settings, "/docs": Docs,
};
export type Theme = "system" | "light" | "dark";

function applyTheme(theme: Theme) {
  const dark = theme === "dark" || (theme === "system" && matchMedia("(prefers-color-scheme: dark)").matches);
  for (const [k, v] of Object.entries(dark ? tokens.dark : tokens.light)) {
    document.documentElement.style.setProperty(`--${k}`, v);
  }
  document.documentElement.style.colorScheme = dark ? "dark" : "light";
}

export function App() {
  const [path, setPath] = useState(location.pathname);
  const [visited, setVisited] = useState(() => new Set([location.pathname]));
  const [theme, setTheme] = useState<Theme>((localStorage.getItem("microdet-theme") as Theme) || "system");
  const [overview, setOverview] = useState<Overview | null>(null);
  const [models, setModels] = useState<Model[]>([]);
  const [modelId, setModelId] = useState("");
  const [error, setError] = useState("");
  const [needsToken, setNeedsToken] = useState(false);
  const [collapsed, setCollapsed] = useState(false);
  const [drawer, setDrawer] = useState(false);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [runtime, setRuntime] = useState<Runtime>(() => (localStorage.getItem("microdet-runtime") === "browser" ? "browser" : "server"));
  const browser = useBrowserRuntime();
  useEffect(() => { localStorage.setItem("microdet-runtime", runtime); }, [runtime]);

  const navigate = useCallback((to: string) => {
    if (to !== location.pathname + location.search) history.pushState(null, "", to);
    const next = location.pathname;
    setPath(next);
    setVisited((v) => new Set(v).add(next));
    setDrawer(false);
  }, []);

  const refresh = useCallback(async () => {
    try {
      const [o, m] = await Promise.all([api.overview(), api.models()]);
      setOverview(o);
      setModels(m);
      setModelId((id) => (m.some((x) => x.id === id) ? id : m[0]?.id ?? ""));
      setError("");
      setNeedsToken(false);
    } catch (e) {
      if (e instanceof ApiError && e.status === 401) setNeedsToken(true);
      else setError((e as Error).message);
    }
  }, []);

  useEffect(() => { refresh(); }, [refresh]);
  useEffect(() => {
    const pop = () => navigate(location.pathname + location.search);
    addEventListener("popstate", pop);
    return () => removeEventListener("popstate", pop);
  }, [navigate]);
  useEffect(() => {
    localStorage.setItem("microdet-theme", theme);
    applyTheme(theme);
    const media = matchMedia("(prefers-color-scheme: dark)");
    const change = () => applyTheme(theme);
    media.addEventListener("change", change);
    return () => media.removeEventListener("change", change);
  }, [theme]);

  useEffect(() => {
    if (!overview?.tools) return;
    const poll = () => api.jobs().then(setJobs).catch(() => {});
    poll();
    const timer = setInterval(poll, 4000);
    return () => clearInterval(timer);
  }, [overview?.tools, path]);

  const model = models.find((m) => m.id === modelId);
  const active = jobs.filter((j) => ["queued", "running", "cancelling"].includes(j.status)).length;
  const title = NAV.find((n) => n[0] === path)?.[1] ?? "Not found";
  useEffect(() => { document.title = `${title} · MicroDet Studio`; }, [title]);

  return (
    <StudioContext.Provider value={{ overview, models, model, setModelId, refresh, navigate, path, theme, setTheme, jobs, runtime, setRuntime }}>
      <div className={`shell${collapsed ? " collapsed" : ""}${drawer ? " drawer" : ""}`}>
        <a className="skip" href="#main">Skip to content</a>
        <header>
          <button type="button" className="icon-button" aria-label="Toggle navigation" aria-expanded={drawer || !collapsed}
            onClick={() => (matchMedia("(max-width: 640px)").matches ? setDrawer(!drawer) : setCollapsed(!collapsed))}><Icon name="menu" /></button>
          <a className="brand" href="/" aria-label="MicroDet Studio home" onClick={(e) => { e.preventDefault(); navigate("/"); }}>
            <Logo /><span>MICRODET STUDIO</span>
          </a>
          <span className="divider" />
          <span className="pill mode">{runtime === "browser" ? "browser-local" : overview?.mode ?? "not connected"}</span>
          {runtime === "browser" ? (
            <span className="top-model">Model <span className="mono">{browser.model?.file ?? "none loaded"}</span></span>
          ) : (
            <label className="top-model">Model
              <select value={modelId} onChange={(e) => setModelId(e.target.value)}>
                {models.length === 0 && <option value="">none loaded</option>}
                {models.map((m) => <option key={m.id} value={m.id}>{m.id}</option>)}
              </select>
            </label>
          )}
          <span className="pill runtime">{runtime === "browser"
            ? browser.status === "ready" && browser.model ? `onnxruntime-web · ${browser.model.device} · ${browser.model.precision}` : "browser: not initialised"
            : model ? `${model.backend} · ${model.device} · ${model.precision}` : "device: unavailable"}</span>
          <span className="spacer" />
          <button type="button" className="icon-button help" aria-label="Help" onClick={() => navigate("/docs")}><Icon name="help" /></button>
          <button type="button" className="theme" aria-label={`Theme: ${theme}`} onClick={() => setTheme(theme === "system" ? "light" : theme === "light" ? "dark" : "system")}>
            <Icon name="theme" /><span>Theme: {theme}</span>
          </button>
        </header>
        <nav aria-label="Main">
          {NAV.map(([to, label, icon]) => (
            <a key={to} href={to} title={label} className={to === "/settings" ? "group" : undefined} aria-current={path === to ? "page" : undefined}
              onClick={(e) => { if (e.ctrlKey || e.metaKey) return; e.preventDefault(); navigate(to); }}>
              <Icon name={icon} /><span className="label">{label}</span>
            </a>
          ))}
        </nav>
        <main id="main">
          {(needsToken || !PAGES[path]) && <PageHeader title={title} />}
          {error && <ErrorPanel message={error} retry={refresh} />}
          {needsToken ? (
            <form className="panel" onSubmit={(e) => { e.preventDefault(); refresh(); }}>
              <Field label="API token for this server">
                {(id) => <input id={id} type="password" autoComplete="off" defaultValue={tokenStore.get()}
                  onChange={(e) => tokenStore.set(e.target.value)} />}
              </Field>
              <button className="primary">Connect</button>
            </form>
          ) : (
            Object.entries(PAGES).filter(([p]) => visited.has(p)).map(([p, Page]) => (
              <div key={p} hidden={p !== path}><Page /></div>
            ))
          )}
        </main>
        <footer>
          <span role="status">{overview ? `MicroDet ${overview.version} · torch ${overview.torch} · ${overview.gpu ?? "no GPU detected"} · ${models.length} model(s) loaded` : "Connecting…"}</span>
          {overview?.tools && <span className="active-jobs">{active} active job{active === 1 ? "" : "s"}</span>}
        </footer>
      </div>
    </StudioContext.Provider>
  );
}
