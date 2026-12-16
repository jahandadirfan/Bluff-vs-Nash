import { pct } from "../api";

/** A half-dial gauge for a bluff chance: green (true) to red (bluff). */
export function Meter({ p, certain, label }: { p: number | null; certain?: boolean; label: string }) {
  const value = p ?? 0;
  const angle = -90 + value * 180;
  const tone = p === null ? "idle" : value >= 0.66 ? "hot" : value >= 0.33 ? "warm" : "cool";
  return (
    <div className={`meter meter-${tone}`}>
      <svg viewBox="0 0 200 116" aria-hidden="true">
        <defs>
          <linearGradient id="meterArc" x1="0" x2="1" y1="0" y2="0">
            <stop offset="0%" stopColor="var(--true)" />
            <stop offset="50%" stopColor="var(--warm)" />
            <stop offset="100%" stopColor="var(--lie)" />
          </linearGradient>
        </defs>
        <path d="M 16 100 A 84 84 0 0 1 184 100" className="meter-track" />
        <path
          d="M 16 100 A 84 84 0 0 1 184 100"
          className="meter-arc"
          style={{ opacity: p === null ? 0.15 : 0.9 }}
        />
        <g style={{ transform: `rotate(${angle}deg)`, transformOrigin: "100px 100px" }} className="meter-needle">
          <line x1="100" y1="100" x2="100" y2="28" />
          <circle cx="100" cy="100" r="7" />
        </g>
      </svg>
      <div className="meter-readout">
        <span className="meter-value">{p === null ? "–" : pct(p)}</span>
        <span className="meter-label">{certain ? "certain lie: counted" : label}</span>
      </div>
    </div>
  );
}
