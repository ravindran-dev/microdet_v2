// Pure helpers (also exercised by node --test).
import type { Detection } from "./types.ts";

export function csvCell(value: unknown): string {
  let text = String(value);
  if (typeof value === "string" && /^[=+\-@\t\r]/.test(text)) text = `'${text}`; // block spreadsheet formulas
  return `"${text.replaceAll('"', '""')}"`;
}

export const toCsv = (rows: unknown[][]) => rows.map((r) => r.map(csvCell).join(",")).join("\r\n") + "\r\n";

export const detectionRows = (detections: Detection[]) => [
  ["class_id", "class_name", "score", "x1_px", "y1_px", "x2_px", "y2_px"],
  ...detections.map((d) => [d.class_id, d.class_name, d.score, ...d.xyxy_original_pixels]),
];

export const filterDetections = (all: Detection[], conf: number, hidden: ReadonlySet<number>) =>
  all.filter((d) => d.score >= conf && !hidden.has(d.class_id));

export const area = (d: Detection) => {
  const [x1, y1, x2, y2] = d.xyxy_original_pixels;
  return Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
};

/** Index of the smallest box containing the point, or -1. */
export function hitTest(detections: Detection[], x: number, y: number): number {
  let best = -1;
  detections.forEach((d, i) => {
    const [x1, y1, x2, y2] = d.xyxy_original_pixels;
    if (x >= x1 && x <= x2 && y >= y1 && y <= y2 && (best < 0 || area(d) < area(detections[best]))) best = i;
  });
  return best;
}

export interface View { scale: number; x: number; y: number }

export const fitView = (iw: number, ih: number, w: number, h: number): View => {
  const scale = Math.min(w / iw, h / ih) || 1;
  return { scale, x: (w - iw * scale) / 2, y: (h - ih * scale) / 2 };
};

/** Zoom while keeping the image point under (cx, cy) fixed. */
export const zoomAt = (v: View, factor: number, cx: number, cy: number): View => {
  const scale = Math.min(40, Math.max(0.02, v.scale * factor));
  const k = scale / v.scale;
  return { scale, x: cx - (cx - v.x) * k, y: cy - (cy - v.y) * k };
};

/** Shell-quote for a POSIX shell. The result is only ever displayed. */
export const quote = (s: string) => (/^[\w./=:,-]+$/.test(s) ? s : `'${s.replaceAll("'", `'\\''`)}'`);

/** Parse trainer progress lines into chart points. */
export function parseEpochs(lines: string[]) {
  const out: { epoch: number; loss: number; map: number | null }[] = [];
  for (const line of lines) {
    const m = /^epoch (\d+)\/\d+ loss ([\d.]+)(?:.*val mAP50-95 ([\d.]+))?/.exec(line);
    if (m) out.push({ epoch: Number(m[1]), loss: Number(m[2]), map: m[3] ? Number(m[3]) : null });
  }
  return out;
}
