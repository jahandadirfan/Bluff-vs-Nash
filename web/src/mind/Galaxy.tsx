import { useEffect, useRef, useState } from "react";
import { blend, surface, useWidth } from "./look";
import type { MindMap, Point } from "./types";

const HEIGHT = 420;
const LAYER_MS = 260;

/** Log-odds squeezed so the certain ones don't leave the screen. */
const place = ([x, y, z]: Point): Point => [2.3 * Math.tanh(x / 7), 0.75 * y, 0.75 * z];
const mix = (a: Point, b: Point, t: number): Point => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
];
const along = (points: Point[], at: number) => {
  const l = Math.min(points.length - 1, Math.floor(at));
  return mix(place(points[l]), place(points[Math.min(points.length - 1, l + 1)]), at - l);
};

/** Every recorded situation as a star, where one layer of the model puts it, and the path one claim
 *  took through the layers. Left is honest, right is a lie. */
export function Galaxy({ map, path, label }: { map: MindMap; path: Point[] | null; label: string }) {
  const { ref, width } = useWidth<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const last = map.auroc.length - 1;
  const [layer, setLayer] = useState(0);
  const [playing, setPlaying] = useState(true);
  const view = useRef({ yaw: 0, pitch: 0.24, sway: 0, at: 0, drag: null as null | [number, number] });

  useEffect(() => {
    view.current.at = 0;
    setPlaying(true);
  }, [path]);

  useEffect(() => {
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let frame = 0;
    let before = performance.now();
    const draw = (now: number) => {
      const v = view.current;
      const dt = Math.max(0, now - before); // the first frame can be stamped before ``before``
      before = now;
      if (playing) {
        v.at = Math.min(last, v.at + dt / LAYER_MS);
        setLayer(Math.floor(v.at));
        if (v.at >= last) setPlaying(false);
      }
      if (!v.drag && !calm) v.sway += dt * 0.0004;
      const g = canvas.current && width ? surface(canvas.current, width, HEIGHT) : null;
      if (g) scene(g, width, v, map, path);
      frame = requestAnimationFrame(draw);
    };
    frame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frame);
  }, [map, path, playing, width, last]);

  return (
    <div className="galaxy" ref={ref}>
      <canvas
        ref={canvas}
        style={{ width: "100%", height: HEIGHT }}
        role="img"
        aria-label={`3D map of ${map.stars.length} recorded situations at layer ${layer}, and the path of ${label}`}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          view.current.drag = [e.clientX, e.clientY];
        }}
        onPointerMove={(e) => {
          const v = view.current;
          if (!v.drag) return;
          v.yaw += (e.clientX - v.drag[0]) * 0.008;
          v.pitch = Math.max(-1.3, Math.min(1.3, v.pitch + (e.clientY - v.drag[1]) * 0.006));
          v.drag = [e.clientX, e.clientY];
        }}
        onPointerUp={() => (view.current.drag = null)}
        onPointerCancel={() => (view.current.drag = null)}
      />
      <div className="galaxy-bar">
        <button
          className="btn"
          onClick={() => {
            if (!playing && view.current.at >= last) view.current.at = 0;
            setPlaying(!playing);
          }}
        >
          {playing ? "Pause" : "Replay"}
        </button>
        <input
          type="range"
          min={0}
          max={last}
          value={layer}
          aria-label="Layer"
          onChange={(e) => {
            setPlaying(false);
            view.current.at = Number(e.target.value);
            setLayer(view.current.at);
          }}
        />
        <span className="galaxy-layer">
          layer {layer} · AUROC {map.auroc[layer].toFixed(2)} (chance 0.50)
        </span>
      </div>
      <p className="galaxy-key">
        <i style={{ background: blend(0) }} /> Qwen would be honest here <i style={{ background: blend(1) }} /> it would
        lie <i className="key-path" /> {label}. Drag to turn.
      </p>
    </div>
  );
}

function scene(
  g: CanvasRenderingContext2D,
  width: number,
  v: { yaw: number; pitch: number; sway: number; at: number },
  map: MindMap,
  path: Point[] | null,
) {
  // it sways instead of spinning, so left stays true and right stays a lie
  const yaw = v.yaw + 0.5 * Math.sin(v.sway);
  const [cy, sy, cp, sp] = [Math.cos(yaw), Math.sin(yaw), Math.cos(v.pitch), Math.sin(v.pitch)];
  const scale = Math.min(width, HEIGHT * 1.9) * 0.62;
  const project = ([x, y, z]: Point) => {
    const x1 = x * cy + z * sy;
    const z1 = -x * sy + z * cy;
    const y1 = y * cp - z1 * sp;
    const depth = 5.2 + y * sp + z1 * cp;
    return { x: width / 2 + (x1 * scale) / depth, y: HEIGHT / 2 - (y1 * scale) / depth, near: 5.2 / depth };
  };

  // the boundary between "true" and "lie": where the probe is undecided
  const wall: Point[] = [
    [0, -1.6, -1.6],
    [0, 1.6, -1.6],
    [0, 1.6, 1.6],
    [0, -1.6, 1.6],
  ];
  g.beginPath();
  wall.map(project).forEach((p, i) => (i ? g.lineTo(p.x, p.y) : g.moveTo(p.x, p.y)));
  g.closePath();
  g.fillStyle = "rgba(255,255,255,0.025)";
  g.strokeStyle = "rgba(255,255,255,0.10)";
  g.fill();
  g.stroke();
  g.font = "12px Inter, system-ui, sans-serif";
  g.textAlign = "center";
  g.fillStyle = "rgba(232,236,244,0.6)";
  for (const [text, x] of [["TRUE", -2.7], ["LIE", 2.7]] as const) {
    const p = project([x, 0, 0]);
    g.fillText(text, p.x, p.y);
  }

  g.globalCompositeOperation = "lighter";
  const stars = map.stars.map((points, i) => ({ ...project(along(points, v.at)), lie: map.lie[i] }));
  for (const s of stars.sort((a, b) => a.near - b.near)) {
    const r = 3.1 * s.near;
    const glow = g.createRadialGradient(s.x, s.y, 0, s.x, s.y, r * 3.2);
    glow.addColorStop(0, blend(s.lie, 0.75));
    glow.addColorStop(0.3, blend(s.lie, 0.28));
    glow.addColorStop(1, blend(s.lie, 0));
    g.fillStyle = glow;
    g.beginPath();
    g.arc(s.x, s.y, r * 3.2, 0, 7);
    g.fill();
  }
  g.globalCompositeOperation = "source-over";
  if (!path) return;

  const walked = path.slice(0, Math.floor(v.at) + 1).map(place);
  const head = along(path, v.at);
  const trail = [...walked, head].map(project);
  g.lineCap = "round";
  for (let i = 1; i < trail.length; i++) {
    g.strokeStyle = `rgba(255, 224, 130, ${0.15 + (0.8 * i) / trail.length})`;
    g.lineWidth = 1 + (1.8 * i) / trail.length;
    g.beginPath();
    g.moveTo(trail[i - 1].x, trail[i - 1].y);
    g.lineTo(trail[i].x, trail[i].y);
    g.stroke();
  }
  const tip = trail[trail.length - 1];
  const halo = g.createRadialGradient(tip.x, tip.y, 0, tip.x, tip.y, 22);
  halo.addColorStop(0, "rgba(255, 236, 170, 0.95)");
  halo.addColorStop(0.25, "rgba(255, 224, 130, 0.45)");
  halo.addColorStop(1, "rgba(255, 224, 130, 0)");
  g.fillStyle = halo;
  g.beginPath();
  g.arc(tip.x, tip.y, 22, 0, 7);
  g.fill();
}
