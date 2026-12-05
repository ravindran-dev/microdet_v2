import assert from "node:assert/strict";
import { test } from "node:test";
import { embeddedManifest, letterbox, postprocess, resizeLinear, roundHalfEven, toOriginal, toTensor } from "../src/lib/localdet.ts";

test("rounding follows Python's round()", () => {
  assert.deepEqual([0.5, 1.5, 2.5, -0.5, 2.4, 2.6].map(roundHalfEven), [0, 2, 2, -0, 2, 3]);
});

test("letterbox pads with 114 and maps boxes back to original pixels", () => {
  const rgba = new Uint8Array(400 * 200 * 4).fill(200);
  const { rgb, meta } = letterbox(rgba, 400, 200, [160, 160]);
  assert.deepEqual(meta, { scaleX: 0.4, scaleY: 0.4, padX: 0, padY: 40, origW: 400, origH: 200 });
  assert.equal(rgb[0], 114); // top padding
  assert.equal(rgb[(60 * 160 + 80) * 3], 200); // image area
  assert.deepEqual(toOriginal([0, 40, 160, 120], meta), [0, 0, 400, 200]);
  assert.deepEqual(toOriginal([-5, 0, 170, 130], meta), [0, 0, 400, 200]); // clamped
  assert.equal(resizeLinear(rgba, 400, 200, 400, 200).length, 400 * 200 * 3);
});

test("normalisation is (x / 255 - mean) / std in NCHW order", () => {
  const t = toTensor(new Uint8Array([255, 0, 51]), 1, 1, [0.5, 0.5, 0.2], [0.5, 0.25, 0.1]);
  assert.ok(Math.abs(t[0] - 1) < 1e-6 && Math.abs(t[1] + 2) < 1e-6 && Math.abs(t[2] - 0) < 1e-6);
});

test("NMS is class-aware, strict on score and IoU, and honours max_det", () => {
  const boxes = new Float32Array([0, 0, 10, 10, 1, 1, 11, 11, 0, 0, 10, 10, 50, 50, 40, 60]);
  // 4 points, 2 classes; the last box is degenerate (x2 < x1) and must be dropped.
  const scores = new Float32Array([0.9, 0.1, 0.8, 0.7, 0.25, 0.6, 0.99, 0.99]);
  const base = { conf: 0.25, iou: 0.5, maxDet: 300, agnostic: false };
  const out = postprocess(boxes, scores, 4, 2, base);
  assert.deepEqual(out.map((d) => [d.cls, d.score.toFixed(2)]), [["0", "0.90"], ["1", "0.70"]].map(([c, s]) => [Number(c), s]));
  assert.equal(postprocess(boxes, scores, 4, 2, { ...base, agnostic: true }).length, 1);
  assert.equal(postprocess(boxes, scores, 4, 2, { ...base, maxDet: 1 }).length, 1);
  assert.equal(postprocess(boxes, scores, 4, 2, { ...base, classes: [1] })[0].cls, 1);
  assert.equal(postprocess(boxes, scores, 4, 2, { ...base, iou: 0.99 }).length, 4); // no pair overlaps that much
});

test("the manifest embedded by microdet export is read from ONNX metadata_props", () => {
  const enc = new TextEncoder();
  const field = (n: number, body: Uint8Array) => new Uint8Array([(n << 3) | 2, body.length, ...body]);
  const value = enc.encode(JSON.stringify({ names: ["a"], input_size: [64, 64], microdet: "x", config: { name: "n", mean: [0, 0, 0], std: [1, 1, 1] } }));
  const entry = new Uint8Array([...field(1, enc.encode("microdet")), (2 << 3) | 2, value.length & 0x7f | 0x80, value.length >> 7, ...value]);
  const model = new Uint8Array([0x08, 0x09, ...field(2, enc.encode("pytorch")), (14 << 3) | 2, entry.length & 0x7f | 0x80, entry.length >> 7, ...entry]);
  assert.deepEqual(embeddedManifest(model)?.names, ["a"]);
  assert.equal(embeddedManifest(new Uint8Array([0x08, 0x09])), null);
  assert.equal(embeddedManifest(new Uint8Array([0xff, 0xff])), null);
});
