import { type PointerEvent, type ReactNode, useCallback, useEffect, useRef, useState } from "react";
import { fitView, hitTest, type View, zoomAt } from "../lib/export.ts";
import type { Detection } from "../lib/types.ts";

export const classColor = (id: number) => `hsl(${(170 + id * 222.5) % 360} 75% 55%)`;
export interface Style { boxes: boolean; labels: boolean; opacity: number; selected: number }

/** Draw boxes in image coordinates; `unit` is image pixels per screen pixel. */
export function drawDetections(ctx: CanvasRenderingContext2D, list: Detection[], width: number, height: number, unit: number, style: Style) {
  ctx.save();
  ctx.globalAlpha = style.opacity;
  list.forEach((d, i) => {
    const [x1, y1, x2, y2] = d.xyxy_original_pixels;
    const selected = i === style.selected;
    if (style.boxes) {
      ctx.lineWidth = (selected ? 5 : 3.5) * unit;
      ctx.strokeStyle = "rgba(0,0,0,.65)"; // outline keeps boxes visible on any background
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.lineWidth = (selected ? 3 : 1.5) * unit;
      ctx.strokeStyle = classColor(d.class_id);
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    }
    // Labels on tiny boxes would hide the object, so they appear only when selected.
    if (style.labels && (selected || (x2 - x1) / unit >= 28)) {
      const text = `${d.class_name} ${d.score.toFixed(2)}`;
      ctx.font = `${11 * unit}px system-ui, sans-serif`;
      const w = ctx.measureText(text).width + 6 * unit;
      const h = 15 * unit;
      const x = Math.max(0, Math.min(x1, width - w));
      const y = y1 - h >= 0 ? y1 - h : Math.max(0, Math.min(y1, height - h));
      ctx.fillStyle = classColor(d.class_id);
      ctx.fillRect(x, y, w, h);
      ctx.fillStyle = "#000";
      ctx.fillText(text, x + 3 * unit, y + 11 * unit);
    }
  });
  ctx.restore();
}

export type Mode = "original" | "annotated" | "compare";

export function ImageCanvas({ bitmap, detections, mode, split, style, onSelect, children }: {
  bitmap: ImageBitmap; detections: Detection[]; mode: Mode; split: number; style: Style; onSelect: (i: number) => void; children?: ReactNode;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [view, setView] = useState<View>({ scale: 1, x: 0, y: 0 });
  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const fit = useCallback(() => setView(fitView(bitmap.width, bitmap.height, size.w, size.h)), [bitmap, size]);

  useEffect(() => {
    const observer = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: e.contentRect.height }));
    observer.observe(ref.current!);
    return () => observer.disconnect();
  }, []);
  useEffect(() => { if (size.w) fit(); }, [fit, size.w]);

  useEffect(() => {
    const canvas = ref.current!;
    const dpr = devicePixelRatio || 1;
    canvas.width = Math.round(size.w * dpr);
    canvas.height = Math.round(size.h * dpr);
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr * view.scale, 0, 0, dpr * view.scale, dpr * view.x, dpr * view.y);
    ctx.imageSmoothingEnabled = view.scale < 4;
    ctx.drawImage(bitmap, 0, 0);
    if (mode === "original") return;
    ctx.save();
    if (mode === "compare") {
      const cut = bitmap.width * split;
      ctx.beginPath();
      ctx.rect(cut, -1e5, 1e6, 2e5);
      ctx.clip();
      ctx.fillStyle = "#fff";
      ctx.fillRect(cut, 0, 2 / view.scale, bitmap.height);
    }
    drawDetections(ctx, detections, bitmap.width, bitmap.height, 1 / view.scale, style);
    ctx.restore();
  }, [bitmap, detections, mode, split, style, view, size]);

  // A non-passive listener is needed to stop the page scrolling while zooming.
  useEffect(() => {
    const canvas = ref.current!;
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const r = canvas.getBoundingClientRect();
      setView((v) => zoomAt(v, e.deltaY < 0 ? 1.2 : 1 / 1.2, e.clientX - r.left, e.clientY - r.top));
    };
    canvas.addEventListener("wheel", wheel, { passive: false });
    return () => canvas.removeEventListener("wheel", wheel);
  }, []);

  const zoom = (f: number) => setView((v) => zoomAt(v, f, size.w / 2, size.h / 2));
  const pan = (dx: number, dy: number) => setView((v) => ({ ...v, x: v.x + dx, y: v.y + dy }));
  const up = (e: PointerEvent) => {
    if (drag.current && !drag.current.moved && mode !== "original") {
      const r = ref.current!.getBoundingClientRect();
      onSelect(hitTest(detections, (e.clientX - r.left - view.x) / view.scale, (e.clientY - r.top - view.y) / view.scale));
    }
    drag.current = null;
  };
  return (
    <>
      <canvas ref={ref} className="viewer" tabIndex={0} role="img"
        aria-label={`Image ${bitmap.width} by ${bitmap.height} pixels with ${mode === "original" ? 0 : detections.length} boxes. Arrow keys pan, plus and minus zoom, 0 fits.`}
        onPointerDown={(e) => { drag.current = { x: e.clientX, y: e.clientY, moved: false }; e.currentTarget.setPointerCapture(e.pointerId); }}
        onPointerMove={(e) => {
          const d = drag.current;
          if (!d) return;
          const dx = e.clientX - d.x, dy = e.clientY - d.y;
          if (d.moved || Math.abs(dx) + Math.abs(dy) > 3) { pan(dx, dy); drag.current = { x: e.clientX, y: e.clientY, moved: true }; }
        }}
        onPointerUp={up}
        onKeyDown={(e) => {
          const moves: Record<string, () => void> = {
            ArrowLeft: () => pan(40, 0), ArrowRight: () => pan(-40, 0), ArrowUp: () => pan(0, 40), ArrowDown: () => pan(0, -40),
            "+": () => zoom(1.25), "=": () => zoom(1.25), "-": () => zoom(0.8), "0": fit,
          };
          if (moves[e.key]) { e.preventDefault(); moves[e.key](); }
        }} />
      <div className="viewer-bar">
        <button type="button" onClick={fit}>Fit</button>
        <button type="button" aria-label="Zoom out" onClick={() => zoom(0.8)}>−</button>
        <button type="button" aria-label="Zoom in" onClick={() => zoom(1.25)}>+</button>
        <span className="muted mono">{Math.round(view.scale * 100)}%</span>
        {children}
      </div>
    </>
  );
}
