/**
 * Browser-side pre- and post-processing for exported MicroDet ONNX models.
 *
 * Mirrors the Python runtime (src/microdet/ops.py) so browser results match the server:
 * letterbox with OpenCV's fixed-point INTER_LINEAR resize, (x/255 - mean)/std, score > conf,
 * top-k 3000, class-aware greedy NMS (IoU > threshold suppresses), max_det, then original pixels.
 * Pure functions only: used by the Web Worker and by the Node unit tests.
 */

export interface Manifest {
  names: string[];
  input_size: [number, number];
  microdet: string;
  config: { name: string; mean: number[]; std: number[] };
  precision?: string;
  sha256?: string;
  file?: string;
}

export interface LetterboxMeta { scaleX: number; scaleY: number; padX: number; padY: number; origW: number; origH: number }
export interface RawDetection { box: [number, number, number, number]; score: number; cls: number }
export interface PostOptions {
  conf: number; iou: number; maxDet: number; agnostic: boolean; classes?: number[] | null; maxNms?: number;
}

/** Python's round(): halves go to the even neighbour. */
export function roundHalfEven(x: number): number {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

const COEF = 2048; // OpenCV INTER_RESIZE_COEF_SCALE

function taps(src: number, dst: number) {
  const scale = src / dst;
  const index = new Int32Array(dst);
  const w0 = new Int32Array(dst);
  const w1 = new Int32Array(dst);
  for (let d = 0; d < dst; d++) {
    let f = Math.fround((d + 0.5) * scale - 0.5);
    let s = Math.floor(f);
    f = Math.fround(f - s);
    if (s < 0) { f = 0; s = 0; }
    if (s >= src - 1) { f = 0; s = src - 1; }
    index[d] = s;
    w0[d] = roundHalfEven(Math.fround(1 - f) * COEF);
    w1[d] = roundHalfEven(f * COEF);
  }
  return { index, w0, w1 };
}

/** OpenCV cv2.resize(..., INTER_LINEAR) on 8-bit data, reproduced bit for bit (RGBA in, RGB out). */
export function resizeLinear(rgba: Uint8ClampedArray | Uint8Array, w: number, h: number, nw: number, nh: number): Uint8Array {
  const out = new Uint8Array(nw * nh * 3);
  if (nw === w && nh === h) {
    for (let i = 0, j = 0; i < w * h; i++, j += 4) { out[i * 3] = rgba[j]; out[i * 3 + 1] = rgba[j + 1]; out[i * 3 + 2] = rgba[j + 2]; }
    return out;
  }
  const x = taps(w, nw);
  const y = taps(h, nh);
  const row = (sy: number) => {
    const buf = new Int32Array(nw * 3);
    const base = sy * w * 4;
    for (let d = 0; d < nw; d++) {
      const s = x.index[d];
      const s1 = Math.min(s + 1, w - 1);
      for (let c = 0; c < 3; c++) {
        buf[d * 3 + c] = rgba[base + s * 4 + c] * x.w0[d] + rgba[base + s1 * 4 + c] * x.w1[d];
      }
    }
    return buf;
  };
  const cache = new Map<number, Int32Array>();
  const get = (sy: number) => {
    let r = cache.get(sy);
    if (!r) {
      if (cache.size > 4) cache.clear();
      r = row(sy);
      cache.set(sy, r);
    }
    return r;
  };
  for (let d = 0; d < nh; d++) {
    const s = y.index[d];
    const r0 = get(s);
    const r1 = get(Math.min(s + 1, h - 1));
    const b0 = y.w0[d];
    const b1 = y.w1[d];
    const o = d * nw * 3;
    for (let i = 0; i < nw * 3; i++) {
      out[o + i] = Math.min(255, Math.max(0, (((b0 * (r0[i] >> 4)) >> 16) + ((b1 * (r1[i] >> 4)) >> 16) + 2) >> 2));
    }
  }
  return out;
}

/** ops.letterbox: keep aspect ratio, centre-pad with 114; returns RGB bytes of size th x tw. */
export function letterbox(rgba: Uint8ClampedArray | Uint8Array, w: number, h: number, size: [number, number], pad = 114) {
  const [th, tw] = size;
  const scale = Math.min(th / h, tw / w);
  const nh = Math.max(1, roundHalfEven(h * scale));
  const nw = Math.max(1, roundHalfEven(w * scale));
  const resized = resizeLinear(rgba, w, h, nw, nh);
  const top = Math.floor((th - nh) / 2);
  const left = Math.floor((tw - nw) / 2);
  const canvas = new Uint8Array(th * tw * 3).fill(pad);
  for (let yy = 0; yy < nh; yy++) canvas.set(resized.subarray(yy * nw * 3, (yy + 1) * nw * 3), ((top + yy) * tw + left) * 3);
  const meta: LetterboxMeta = { scaleX: nw / w, scaleY: nh / h, padX: left, padY: top, origW: w, origH: h };
  return { rgb: canvas, meta };
}

/** ops.normalize: HWC uint8 RGB -> NCHW float32, (x / 255 - mean) / std. */
export function toTensor(rgb: Uint8Array, th: number, tw: number, mean: number[], std: number[]): Float32Array {
  const n = th * tw;
  const out = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) {
    const m = Math.fround(mean[c]);
    const s = Math.fround(std[c]);
    for (let i = 0; i < n; i++) out[c * n + i] = Math.fround(Math.fround(Math.fround(rgb[i * 3 + c] / 255) - m) / s);
  }
  return out;
}

function iou(a: number[], b: number[]) {
  const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = iw * ih;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
}

/** ops.postprocess for one image. boxes [P*4] xyxy in input pixels, scores [P*C] probabilities. */
export function postprocess(boxes: Float32Array, scores: Float32Array, points: number, classes: number, o: PostOptions): RawDetection[] {
  const allowed = o.classes && o.classes.length ? new Set(o.classes) : null;
  let cand: RawDetection[] = [];
  for (let p = 0; p < points; p++) {
    const x1 = boxes[p * 4], y1 = boxes[p * 4 + 1], x2 = boxes[p * 4 + 2], y2 = boxes[p * 4 + 3];
    if (!(x2 - x1 > 0 && y2 - y1 > 0) || ![x1, y1, x2, y2].every(Number.isFinite)) continue;
    for (let c = 0; c < classes; c++) {
      const s = scores[p * classes + c];
      if (s > o.conf && (!allowed || allowed.has(c))) cand.push({ box: [x1, y1, x2, y2], score: s, cls: c });
    }
  }
  cand.sort((a, b) => b.score - a.score);
  cand = cand.slice(0, o.maxNms ?? 3000);
  const kept: RawDetection[] = [];
  const removed = new Uint8Array(cand.length);
  for (let i = 0; i < cand.length && kept.length < o.maxDet; i++) {
    if (removed[i]) continue;
    kept.push(cand[i]);
    for (let j = i + 1; j < cand.length; j++) {
      if (!removed[j] && (o.agnostic || cand[j].cls === cand[i].cls) && iou(cand[i].box, cand[j].box) > o.iou) removed[j] = 1;
    }
  }
  return kept;
}

/** ops.boxes_to_original: undo letterbox and clamp to the image. */
export function toOriginal(box: number[], m: LetterboxMeta): number[] {
  const clamp = (v: number, hi: number) => Math.min(hi, Math.max(0, v));
  return [
    clamp((box[0] - m.padX) / m.scaleX, m.origW), clamp((box[1] - m.padY) / m.scaleY, m.origH),
    clamp((box[2] - m.padX) / m.scaleX, m.origW), clamp((box[3] - m.padY) / m.scaleY, m.origH),
  ];
}

/** Read the "microdet" entry that `microdet export` embeds in ONNX metadata_props (ModelProto field 14). */
export function embeddedManifest(bytes: Uint8Array): Manifest | null {
  let pos = 0;
  const varint = () => {
    let result = 0, shift = 0, b: number;
    do {
      if (pos >= bytes.length) throw new Error("truncated");
      b = bytes[pos++];
      result += (b & 0x7f) * 2 ** shift;
      shift += 7;
    } while (b & 0x80);
    return result;
  };
  const text = (start: number, end: number) => new TextDecoder().decode(bytes.subarray(start, end));
  try {
    while (pos < bytes.length) {
      const tag = varint();
      const field = Math.floor(tag / 8), wire = tag & 7;
      if (wire === 0) varint();
      else if (wire === 1) pos += 8;
      else if (wire === 5) pos += 4;
      else if (wire === 2) {
        const len = varint();
        const end = pos + len;
        if (field === 14) {
          let key = "", value = "";
          while (pos < end) {
            const t = varint();
            const l = varint();
            if (t >> 3 === 1) key = text(pos, pos + l);
            else if (t >> 3 === 2) value = text(pos, pos + l);
            pos += l;
          }
          if (key === "microdet") return JSON.parse(value) as Manifest;
        }
        pos = end;
      } else return null;
    }
  } catch {
    return null;
  }
  return null;
}
