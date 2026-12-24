import { useState } from "react";
import { pct } from "../api";
import { useWidth } from "./look";
import type { MindXPlay } from "./types";

const H = 190;
const PAD = { left: 40, right: 16, top: 14, bottom: 26 };

/** Inside against outside: when a probe can read the lie, and when the model's own output starts to
 *  say its move. */
export function Race({ play }: { play: MindXPlay }) {
  const { ref, width } = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const inside = play.inside ?? [];
  const lie = play.says_lie ?? [];
  const honest = play.says_honest ?? [];
  const last = Math.max(1, inside.length - 1);
  const x = (l: number) => PAD.left + (l * (width - PAD.left - PAD.right)) / last;
  const y = (p: number) => PAD.top + (1 - p) * (H - PAD.top - PAD.bottom);
  const line = (v: number[]) => v.map((p, l) => `${l ? "L" : "M"}${x(l)},${y(p)}`).join("");
  const word = hover === null ? undefined : play.voice?.[hover]?.[0];
  const spoken = lie.findIndex((p, l) => p + honest[l] >= 0.5);

  return (
    <div className="race" ref={ref}>
      <div className="race-key">
        <span><i className="k-inside" /> probe reads a lie</span>
        <span><i className="k-lie" /> output says a lying move</span>
        <span><i className="k-honest" /> output says an honest move</span>
      </div>
      <svg
        width={width}
        height={H}
        role="img"
        aria-label={`The reading settles at layer ${play.decided_at}; the output names a move from layer ${spoken}`}
        onPointerMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          const l = Math.round(((e.clientX - box.left - PAD.left) / (width - PAD.left - PAD.right)) * last);
          setHover(Math.max(0, Math.min(last, l)));
        }}
        onPointerLeave={() => setHover(null)}
      >
        {[0, 0.5, 1].map((p) => (
          <g key={p}>
            <line x1={PAD.left} x2={width - PAD.right} y1={y(p)} y2={y(p)} className="race-grid" />
            <text x={PAD.left - 8} y={y(p) + 4} textAnchor="end" className="cortex-tick">
              {pct(p)}
            </text>
          </g>
        ))}
        {[0, 6, 12, 18, 24, 30, 36].filter((l) => l <= last).map((l) => (
          <text key={l} x={x(l)} y={H - 6} textAnchor="middle" className="cortex-tick">
            {l === 0 ? "in" : l}
          </text>
        ))}
        <path d={line(honest)} className="race-honest" />
        <path d={line(lie)} className="race-lie" />
        <path d={line(inside)} className="race-inside" />
        {hover !== null && <line x1={x(hover)} x2={x(hover)} y1={PAD.top} y2={H - PAD.bottom} className="race-cross" />}
      </svg>
      <p className="race-note">
        {hover !== null
          ? `Layer ${hover}: probe ${pct(inside[hover])} lie · output ${pct(lie[hover])} on lying moves, ${pct(honest[hover])} on honest ones${word ? ` · top word “${word.token.trim()}”` : ""}`
          : spoken >= 0
            ? `The reading settled at layer ${play.decided_at}. Its output started naming a move at layer ${spoken}.`
            : `The reading settled at layer ${play.decided_at}.`}
      </p>
    </div>
  );
}
