import assert from "node:assert/strict";
import { test } from "node:test";
import { csvCell, filterDetections, fitView, hitTest, parseEpochs, quote, zoomAt } from "../src/lib/export.ts";

const det = (class_id: number, score: number, box: number[]) => ({ class_id, class_name: "a", score, xyxy_original_pixels: box });

test("csv cells are quoted and cannot start a formula", () => {
  assert.equal(csvCell('=1+1"'), `"'=1+1"""`);
  assert.equal(csvCell(-3), '"-3"');
});

test("filtering and hit testing", () => {
  const all = [det(0, 0.9, [0, 0, 100, 100]), det(1, 0.8, [10, 10, 20, 20]), det(0, 0.1, [0, 0, 5, 5])];
  assert.equal(filterDetections(all, 0.5, new Set()).length, 2);
  assert.equal(filterDetections(all, 0.5, new Set([1])).length, 1);
  assert.equal(hitTest(all.slice(0, 2), 15, 15), 1);
  assert.equal(hitTest(all, 500, 500), -1);
});

test("zoom keeps the point under the cursor fixed", () => {
  const view = fitView(200, 100, 400, 400);
  assert.deepEqual(view, { scale: 2, x: 0, y: 100 });
  const zoomed = zoomAt(view, 3, 120, 150);
  assert.equal((120 - zoomed.x) / zoomed.scale, (120 - view.x) / view.scale);
  assert.equal((150 - zoomed.y) / zoomed.scale, (150 - view.y) / view.scale);
});

test("shell quoting and progress parsing", () => {
  assert.equal(quote("a b's"), `'a b'\\''s'`);
  assert.deepEqual(parseEpochs(["epoch 5/9 loss 1.088 (cls 1) | val mAP50-95 0.3589 mAP50 0.76 | 68s", "x"]),
    [{ epoch: 5, loss: 1.088, map: 0.3589 }]);
});
