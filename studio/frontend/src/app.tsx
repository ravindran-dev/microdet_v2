import { type ReactNode, useCallback, useEffect, useState } from "react";
import tokens from "../../../src/microdet/tokens.json";
import { api, ApiError, tokenStore } from "./lib/api.ts";
import type { Model, Overview } from "./lib/types.ts";
import { ErrorPanel, Field } from "./components.tsx";
import { StudioContext } from "./state.ts";
import { Detect } from "./features/detect.tsx";
import { Datasets } from "./features/datasets.tsx";
import { Benchmarks, ExportPage, Train, Validate } from "./features/jobs.tsx";
import { Models } from "./features/models.tsx";
import { Home } from "./features/overview.tsx";
import { Docs, Settings } from "./features/settings.tsx";

const NAV: [string, string, string][] = [
  ["/", "Overview", "⌂"], ["/detect", "Detect", "▣"], ["/models", "Models", "◆"], ["/datasets", "Datasets", "▤"],
  ["/train", "Train", "↻"], ["/validate", "Validate", "✓"], ["/benchmarks", "Benchmarks", "◔"],
  ["/export", "Export", "⇥"], ["/settings", "Settings", "⚙"], ["/docs", "Docs", "?"],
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

  const model = models.find((m) => m.id === modelId);
  const title = NAV.find((n) => n[0] === path)?.[1] ?? "Not found";
  useEffect(() => { document.title = `${title} · MicroDet Studio`; }, [title]);

  return (
    <StudioContext.Provider value={{ overview, models, model, setModelId, refresh, navigate, path, theme, setTheme }}>
      <div className={`shell${collapsed ? " collapsed" : ""}${drawer ? " drawer" : ""}`}>
        <a className="skip" href="#main">Skip to content</a>
        <header>
          <button type="button" className="menu" aria-label="Toggle navigation" aria-expanded={drawer || !collapsed}
            onClick={() => (matchMedia("(max-width: 640px)").matches ? setDrawer(!drawer) : setCollapsed(!collapsed))}>☰</button>
          <strong className="mark">MICRODET STUDIO</strong>
          <span className="badge">{overview?.mode ?? "not connected"}</span>
          <label className="top-model">Model
            <select value={modelId} onChange={(e) => setModelId(e.target.value)}>
              {models.length === 0 && <option value="">none loaded</option>}
              {models.map((m) => <option key={m.id} value={m.id}>{m.id}</option>)}
            </select>
          </label>
          <span className="badge mono">{model ? `${model.backend} · ${model.device} · ${model.precision}` : "device: unavailable"}</span>
          <span className="spacer" />
          <button type="button" aria-label="Help" onClick={() => navigate("/docs")}>?</button>
          <button type="button" onClick={() => setTheme(theme === "system" ? "light" : theme === "light" ? "dark" : "system")}>
            Theme: {theme}
          </button>
        </header>
        <nav aria-label="Main">
          {NAV.map(([to, label, icon]) => (
            <a key={to} href={to} title={label} aria-current={path === to ? "page" : undefined}
              onClick={(e) => { if (e.ctrlKey || e.metaKey) return; e.preventDefault(); navigate(to); }}>
              <span aria-hidden="true">{icon}</span><span className="label">{label}</span>
            </a>
          ))}
        </nav>
        <main id="main">
          <h1>{title}</h1>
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
        <footer role="status">
          {overview ? `MicroDet ${overview.version} · torch ${overview.torch} · ${overview.gpu ?? "no GPU detected"} · ${models.length} model(s) loaded` : "Connecting…"}
        </footer>
      </div>
    </StudioContext.Provider>
  );
}
