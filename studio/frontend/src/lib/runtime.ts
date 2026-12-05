import { api } from "./api.ts";
import * as browser from "./browser.ts";
import type { Prediction } from "./types.ts";
import type { Runtime } from "../state.ts";

export interface DetectOptions { conf: number; iou?: number; maxDet?: number; imgsz?: string; agnostic?: boolean }

/** One detection through the chosen runtime: the local server (upload) or this browser (no upload). */
export function detect(runtime: Runtime, modelId: string | undefined, blob: Blob, name: string, o: DetectOptions, signal?: AbortSignal): Promise<Prediction> {
  if (runtime === "browser") {
    return browser.predict(blob, name, { conf: o.conf, iou: o.iou ?? 0.45, maxDet: o.maxDet ?? 300, agnostic: o.agnostic ?? false }, signal);
  }
  if (!modelId) return Promise.reject(new Error("No model is loaded on the server."));
  return api.predict(blob, name, {
    model: modelId, conf: String(o.conf), iou: String(o.iou ?? 0.45), max_det: String(o.maxDet ?? 300), imgsz: o.imgsz ?? "",
    agnostic_nms: String(o.agnostic ?? false),
  }, signal);
}
