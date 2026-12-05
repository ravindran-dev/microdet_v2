/**
 * Browser-local runtime: an exported MicroDet ONNX model running in a Web Worker.
 * Media never leaves the browser. The model file (not media) is cached in Cache Storage
 * so it survives a reload; "Forget" removes it.
 */
import { useSyncExternalStore } from "react";
import { embeddedManifest, type Manifest, type PostOptions } from "./localdet.ts";
import type { Prediction } from "./types.ts";

export interface BrowserModel {
  id: string; file: string; names: string[]; inputShape: [number, number]; precision: string;
  device: string; initMs: number; warmupMs: number; bytes: number; checksum: "verified" | "no manifest"; fallback: string[];
}
export interface BrowserState { status: "empty" | "loading" | "ready" | "error"; model: BrowserModel | null; error: string; cached: boolean }

const CACHE = "microdet-browser-model";
const KEY_MODEL = "/browser-model/model.onnx";
const KEY_INFO = "/browser-model/info.json";

let state: BrowserState = { status: "empty", model: null, error: "", cached: false };
const listeners = new Set<() => void>();
const set = (next: Partial<BrowserState>) => { state = { ...state, ...next }; listeners.forEach((l) => l()); };
export const useBrowserRuntime = () => useSyncExternalStore((l) => { listeners.add(l); return () => listeners.delete(l); }, () => state);

let worker: Worker | null = null;
let current: { bytes: ArrayBuffer; manifest: Manifest; file: string } | null = null;
let seq = 0;
const pending = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void }>();

function spawn() {
  worker = new Worker(new URL("../workers/detect.ts", import.meta.url), { type: "module" });
  worker.onmessage = (e) => {
    const p = pending.get(e.data.id);
    if (!p) return;
    pending.delete(e.data.id);
    if (e.data.type === "error") p.reject(new Error(e.data.message));
    else p.resolve(e.data);
  };
  worker.onerror = (e) => {
    const err = new Error(e.message || "The browser runtime stopped unexpectedly.");
    pending.forEach((p) => p.reject(err));
    pending.clear();
  };
  return worker;
}

function call(message: Record<string, unknown>, transfer: Transferable[] = []): Promise<any> {
  const id = ++seq;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    (worker ?? spawn()).postMessage({ ...message, id }, transfer);
  });
}

async function sha256(bytes: ArrayBuffer) {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export const webgpuAvailable = () => typeof navigator !== "undefined" && "gpu" in navigator;

async function start(bytes: ArrayBuffer, manifest: Manifest, file: string, checksum: BrowserModel["checksum"]) {
  current = { bytes, manifest, file };
  set({ status: "loading", error: "" });
  const id = `${manifest.config?.name ?? "model"}:${file}`;
  const reply = await call({ type: "load", id, bytes: bytes.slice(0), manifest, providers: ["webgpu", "wasm"] });
  set({
    status: "ready",
    model: {
      id, file, names: manifest.names, inputShape: manifest.input_size, precision: manifest.precision ?? "fp32",
      device: reply.device, initMs: reply.init_ms, warmupMs: reply.warmup_ms, bytes: bytes.byteLength, checksum, fallback: reply.fallback,
    },
  });
}

/** Load an exported model: the .onnx file, optionally with the .json manifest written next to it. */
export async function loadFiles(files: File[]) {
  const onnx = files.find((f) => f.name.toLowerCase().endsWith(".onnx"));
  const json = files.find((f) => f.name.toLowerCase().endsWith(".json"));
  try {
    if (!onnx) throw new Error("Choose an .onnx file made by microdet export (optionally with its .json manifest).");
    if (onnx.size > 200 * 1024 * 1024) throw new Error("The model is larger than 200 MB.");
    const bytes = await onnx.arrayBuffer();
    let manifest = embeddedManifest(new Uint8Array(bytes));
    let checksum: BrowserModel["checksum"] = "no manifest";
    if (json) {
      const side = JSON.parse(await json.text()) as Manifest;
      if (side.sha256 && side.sha256 !== (await sha256(bytes))) throw new Error(`${onnx.name} does not match the checksum in ${json.name}.`);
      manifest = { ...side, ...(manifest ?? {}), precision: side.precision ?? manifest?.precision };
      checksum = "verified";
    }
    if (!manifest?.names || !manifest.input_size || !manifest.config?.mean) {
      throw new Error(`${onnx.name} has no MicroDet metadata. Export it with: microdet export model=best.pt format=onnx`);
    }
    await start(bytes, manifest, onnx.name, checksum);
    await remember(bytes, manifest, onnx.name, checksum);
  } catch (e) {
    set({ status: "error", error: (e as Error).message });
  }
}

async function remember(bytes: ArrayBuffer, manifest: Manifest, file: string, checksum: string) {
  if (!("caches" in self)) return;
  try {
    const cache = await caches.open(CACHE);
    await cache.put(KEY_MODEL, new Response(bytes));
    await cache.put(KEY_INFO, new Response(JSON.stringify({ manifest, file, checksum })));
    set({ cached: true });
  } catch {
    set({ cached: false }); // storage full or blocked: the model still works for this session
  }
}

/** Reload the cached model, if any, without asking for the file again. */
export async function restore() {
  if (state.status !== "empty" || !("caches" in self)) return;
  try {
    const cache = await caches.open(CACHE);
    const [m, i] = await Promise.all([cache.match(KEY_MODEL), cache.match(KEY_INFO)]);
    if (!m || !i) return;
    const info = await i.json();
    set({ cached: true });
    await start(await m.arrayBuffer(), info.manifest, info.file, info.checksum);
  } catch (e) {
    set({ status: "error", error: `The cached model could not be loaded: ${(e as Error).message}` });
  }
}

export async function forget() {
  if ("caches" in self) await caches.delete(CACHE);
  worker?.terminate();
  worker = null;
  current = null;
  set({ status: "empty", model: null, error: "", cached: false });
}

/** Run one image. Cancelling stops the worker and reloads the model in the background. */
export async function predict(file: Blob, name: string, options: PostOptions, signal?: AbortSignal): Promise<Prediction> {
  if (state.status !== "ready") throw new Error("Load an ONNX model for this browser first.");
  const t0 = performance.now();
  const bitmap = await createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none", imageOrientation: "from-image" });
  const decode = performance.now() - t0;
  const abort = new Promise<never>((_, reject) => {
    signal?.addEventListener("abort", () => {
      worker?.terminate();
      worker = null;
      pending.forEach((p) => p.reject(new DOMException("Cancelled", "AbortError")));
      pending.clear();
      if (current) start(current.bytes, current.manifest, current.file, state.model?.checksum ?? "no manifest").catch(() => undefined);
      reject(new DOMException("Cancelled", "AbortError"));
    }, { once: true });
  });
  const reply = await Promise.race([call({ type: "run", bitmap, options, decode_ms: decode, source: name }, [bitmap]), abort]);
  return reply.result as Prediction;
}
