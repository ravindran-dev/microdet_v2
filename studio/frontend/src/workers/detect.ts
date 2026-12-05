/// <reference lib="webworker" />
/**
 * Browser-local inference worker. Images and the model stay in this browser; nothing is uploaded.
 * WebGPU is tried first, then WebAssembly. One model and one run at a time.
 */
import * as ort from "onnxruntime-web/webgpu";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url";
import { letterbox, postprocess, toOriginal, toTensor, type Manifest, type PostOptions } from "../lib/localdet.ts";

ort.env.wasm.wasmPaths = { wasm: new URL(wasmUrl, self.location.href).href };
ort.env.wasm.numThreads = 1; // threads need cross-origin isolation and a separate worker script; keep it predictable
ort.env.logLevel = "error";

let session: ort.InferenceSession | null = null;
let manifest: Manifest | null = null;
let device = "";
let modelId = "";

async function create(bytes: ArrayBuffer, providers: string[]) {
  const errors: string[] = [];
  for (const ep of providers) {
    try {
      if (ep === "webgpu" && !("gpu" in navigator)) throw new Error("this browser has no WebGPU");
      const s = await ort.InferenceSession.create(new Uint8Array(bytes), { executionProviders: [ep], graphOptimizationLevel: "all" });
      return { s, ep, errors };
    } catch (e) {
      errors.push(`${ep}: ${(e as Error).message ?? e}`);
    }
  }
  throw new Error(`The model could not be initialised in this browser. ${errors.join("; ")}`);
}

async function forward(input: Float32Array, size: [number, number]) {
  const feeds = { images: new ort.Tensor("float32", input, [1, 3, size[0], size[1]]) };
  const out = await session!.run(feeds);
  const boxes = out.boxes, scores = out.scores;
  const data = { boxes: (await boxes.getData()) as Float32Array, scores: (await scores.getData()) as Float32Array, dims: scores.dims };
  boxes.dispose();
  scores.dispose();
  return data;
}

self.onmessage = async (event: MessageEvent) => {
  const msg = event.data;
  try {
    if (msg.type === "load") {
      session?.release();
      session = null;
      manifest = msg.manifest as Manifest;
      modelId = msg.id;
      const t0 = performance.now();
      const { s, ep, errors } = await create(msg.bytes, msg.providers);
      session = s;
      device = ep;
      const t1 = performance.now();
      const size = manifest.input_size;
      await forward(new Float32Array(3 * size[0] * size[1]), size); // warm-up, so the first real run is not a cold start
      const t2 = performance.now();
      self.postMessage({ type: "loaded", id: msg.id, device, init_ms: t1 - t0, warmup_ms: t2 - t1, fallback: errors });
    } else if (msg.type === "run") {
      if (!session || !manifest) throw new Error("No browser model is loaded.");
      const bitmap = msg.bitmap as ImageBitmap;
      const o = msg.options as PostOptions;
      const w = bitmap.width, h = bitmap.height;
      const t0 = performance.now();
      const ctx = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true })!;
      ctx.drawImage(bitmap, 0, 0);
      bitmap.close();
      const rgba = ctx.getImageData(0, 0, w, h).data;
      const size = manifest.input_size;
      const { rgb, meta } = letterbox(rgba, w, h, size);
      const input = toTensor(rgb, size[0], size[1], manifest.config.mean, manifest.config.std);
      const t1 = performance.now();
      const { boxes, scores, dims } = await forward(input, size);
      const t2 = performance.now();
      const kept = postprocess(boxes, scores, Number(dims[1]), Number(dims[2]), o);
      const detections = kept.map((d) => ({
        class_id: d.cls,
        class_name: manifest!.names[d.cls] ?? String(d.cls),
        score: Math.round(d.score * 1e6) / 1e6,
        xyxy_original_pixels: toOriginal(d.box, meta).map((v) => Math.round(v * 100) / 100),
      }));
      const t3 = performance.now();
      self.postMessage({
        type: "result",
        id: msg.id,
        result: {
          schema_version: 1,
          model_id: modelId,
          version: manifest.microdet,
          backend: "onnxruntime-web",
          device,
          precision: manifest.precision ?? "fp32",
          input_shape: [...size],
          original_shape: [h, w],
          detections,
          timing_ms: { decode: msg.decode_ms, preprocess: t1 - t0, forward: t2 - t1, postprocess: t3 - t2 },
          warnings: [],
          source: msg.source,
        },
      });
    }
  } catch (e) {
    self.postMessage({ type: "error", id: msg.id, message: (e as Error).message ?? String(e) });
  }
};
