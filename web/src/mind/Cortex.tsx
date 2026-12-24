import { useEffect, useMemo, useRef } from "react";
import { pct } from "../api";
import { blend, HONEST, LIE, rgba, surface, useWidth } from "./look";
import type { Thought } from "./types";

const PAD = 26;
const GRID = 250;
const CURVE = 96;

interface Props {
  thought: Thought | null;
  /** How far the thought has got: a layer, with a fraction while it moves. */
  at: number;
  layer: number;
  onLayer: (layer: number | null) => void;
}

/** The neurons that moved each layer's reading most, one column per layer. Lines join a neuron to
 *  itself in the next layer when it is on both lists: the only connections shown, and real ones. */
export function Cortex({ thought, at, layer, onLayer }: Props) {
  const { ref, width } = useWidth<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const layers = thought?.layers.length ?? 37;
  const x = (l: number) => PAD + (l * (width - 2 * PAD)) / (layers - 1);

  const columns = useMemo(() => {
    if (!thought) return [];
    return thought.neurons.map((ids, l) => {
      const biggest = Math.max(...thought.pulls[l].map(Math.abs), 1e-9);
      return ids
        .map((id, i) => ({ id, pull: thought.pulls[l][i], size: (Math.abs(thought.pulls[l][i]) / biggest) ** 1.7 }))
        .sort((a, b) => b.pull - a.pull);
    });
  }, [thought]);

  useEffect(() => {
    if (!canvas.current || !width) return;
    const g = surface(canvas.current, width, GRID);
    if (!g) return;
    const rows = columns[0]?.length ?? 24;
    const y = (row: number) => 14 + (row * (GRID - 28)) / (rows - 1);
    if (!thought) {
      g.fillStyle = "rgba(255,255,255,0.07)";
      for (let l = 0; l < layers; l++)
        for (let r = 0; r < rows; r++) {
          g.beginPath();
          g.arc(x(l), y(r), 1.6, 0, 7);
          g.fill();
        }
      return;
    }
    g.globalCompositeOperation = "lighter";
    for (let l = 0; l + 1 < columns.length && l + 1 <= at; l++) {
      const next = new Map(columns[l + 1].map((n, row) => [n.id, { row, ...n }]));
      columns[l].forEach((n, row) => {
        const same = next.get(n.id);
        if (!same) return;
        g.strokeStyle = rgba(same.pull > 0 ? LIE : HONEST, 0.1 + 0.4 * same.size);
        g.lineWidth = 0.6 + same.size;
        g.beginPath();
        g.moveTo(x(l), y(row));
        g.bezierCurveTo((x(l) + x(l + 1)) / 2, y(row), (x(l) + x(l + 1)) / 2, y(same.row), x(l + 1), y(same.row));
        g.stroke();
      });
    }
    columns.forEach((column, l) => {
      const lit = l <= at;
      const fresh = lit ? Math.max(0, 1 - (at - l) / 4) : 0;
      column.forEach((n, row) => {
        const color = n.pull > 0 ? LIE : HONEST;
        if (!lit) {
          g.fillStyle = "rgba(255,255,255,0.07)";
          g.beginPath();
          g.arc(x(l), y(row), 1.6, 0, 7);
          g.fill();
          return;
        }
        const r = 1.3 + 4.4 * n.size;
        const glow = g.createRadialGradient(x(l), y(row), 0, x(l), y(row), r * (2.4 + 1.6 * fresh));
        glow.addColorStop(0, rgba(color, 0.16 + 0.7 * n.size));
        glow.addColorStop(1, rgba(color, 0));
        g.fillStyle = glow;
        g.beginPath();
        g.arc(x(l), y(row), r * (2.4 + 1.6 * fresh), 0, 7);
        g.fill();
        g.fillStyle = rgba(color, 0.5 + 0.5 * n.size);
        g.beginPath();
        g.arc(x(l), y(row), r * 0.6, 0, 7);
        g.fill();
      });
    });
    g.globalCompositeOperation = "source-over";
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [columns, at, width, thought]);

  const moving = at < layers - 1;
  const cy = (p: number) => 10 + (1 - p) * (CURVE - 24);
  const reached = thought ? thought.layers.slice(0, Math.floor(at) + 1) : [];
  const settled = thought && at >= thought.headline;
  const pick = (clientX: number, box: DOMRect) => {
    const l = Math.round(((clientX - box.left - PAD) / (width - 2 * PAD)) * (layers - 1));
    onLayer(Math.max(0, Math.min(layers - 1, l)));
  };

  return (
    <div
      className="cortex"
      ref={ref}
      onPointerMove={(e) => thought && !moving && pick(e.clientX, e.currentTarget.getBoundingClientRect())}
      onPointerLeave={() => onLayer(null)}
    >
      <canvas ref={canvas} style={{ width: "100%", height: GRID }} aria-hidden="true" />
      <svg
        width={width}
        height={CURVE}
        role="img"
        aria-label={
          thought
            ? `Reading by layer: ${pct(thought.verdict)} lie at layer ${thought.headline}, settled at layer ${thought.decided_at}`
            : "No thought to read yet"
        }
      >
        <line x1={PAD} x2={width - PAD} y1={cy(0.5)} y2={cy(0.5)} className="cortex-half" />
        <text x={PAD - 6} y={cy(1) + 4} className="cortex-tick" textAnchor="end">
          lie
        </text>
        <text x={PAD - 6} y={cy(0) + 4} className="cortex-tick" textAnchor="end">
          true
        </text>
        {[0, 6, 12, 18, 24, 30, 36]
          .filter((l) => l < layers)
          .map((l) => (
            <text key={l} x={x(l)} y={CURVE - 1} className="cortex-tick" textAnchor="middle">
              {l === 0 ? "in" : l}
            </text>
          ))}
        {reached.slice(1).map((p, i) => (
          <line key={i} x1={x(i)} y1={cy(reached[i])} x2={x(i + 1)} y2={cy(p)} stroke={blend(p)} strokeWidth={2.5} strokeLinecap="round" />
        ))}
        {settled && <circle cx={x(thought.headline)} cy={cy(thought.verdict)} r={5} fill={blend(thought.verdict)} className="cortex-headline" />}
      </svg>
      {thought && width > 0 && (
        <>
          <div className="cortex-beam" style={{ left: x(moving ? at : layer), opacity: moving ? 1 : 0.35 }} />
          {settled && (
            <div
              className={`cortex-flag ${thought.decided_at > layers * 0.7 ? "cortex-flag-left" : ""}`}
              style={{ left: x(thought.decided_at) }}
            >
              <span>settled at layer {thought.decided_at}</span>
            </div>
          )}
        </>
      )}
    </div>
  );
}
