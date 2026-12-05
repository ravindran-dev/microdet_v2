import type { Job, Model, Overview, Prediction, Tool } from "./types.ts";

export const tokenStore = {
  get: () => sessionStorage.getItem("microdet-token") ?? "",
  set: (v: string) => sessionStorage.setItem("microdet-token", v),
};

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) { super(message); this.status = status; }
}

export async function request(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  if (tokenStore.get()) headers.set("Authorization", `Bearer ${tokenStore.get()}`);
  let response: Response;
  try {
    response = await fetch(path, { ...init, headers });
  } catch (error) {
    if ((error as Error).name === "AbortError") throw error;
    throw new ApiError(0, "The local server is not reachable.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const detail = body.error ?? (typeof body.detail === "string" ? body.detail : null);
    throw new ApiError(response.status, detail ?? `Request failed (HTTP ${response.status})`);
  }
  return response;
}

const json = async <T>(path: string, init?: RequestInit) => (await request(path, init)).json() as Promise<T>;
const post = <T>(path: string, body?: unknown) =>
  json<T>(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body ?? {}) });

export const api = {
  overview: () => json<Overview>("/api/v1/overview"),
  models: () => json<{ models: Model[] }>("/api/v1/models").then((r) => r.models),
  loadModel: (path: string) => post<Model>("/api/v1/models/load", { path }),
  unloadModel: (id: string) => json(`/api/v1/models/${encodeURIComponent(id)}`, { method: "DELETE" }),
  tools: () => json<{ tools: Tool[] }>("/api/v1/tools").then((r) => r.tools),
  jobs: () => json<{ jobs: Job[] }>("/api/v1/jobs").then((r) => r.jobs),
  job: (id: string) => json<Job>(`/api/v1/jobs/${id}`),
  startJob: (type: string, values: Record<string, string>) => post<Job>("/api/v1/jobs", { type, values }),
  cancelJob: (id: string) => post<Job>(`/api/v1/jobs/${id}/cancel`),
  predict: (file: Blob, name: string, options: Record<string, string>, signal?: AbortSignal) => {
    const form = new FormData();
    form.append("file", file, name);
    for (const [k, v] of Object.entries(options)) if (v !== "") form.append(k, v);
    return json<Prediction>("/api/v1/predict", { method: "POST", body: form, signal });
  },
};

/** Download through fetch so the API token (if any) is sent. */
export async function downloadFrom(path: string, name: string) {
  save(name, await (await request(path)).blob());
}

export function save(name: string, blob: Blob) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
