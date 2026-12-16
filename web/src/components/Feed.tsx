import { pct } from "../api";
import type { Step, View } from "../types";

export function Feed({ view, shown }: { view: View; shown: number }) {
  const steps: Step[] = view.feed.slice(0, shown).slice(-40).reverse();
  return (
    <div className="feed glass">
      <h3>Table talk</h3>
      <ol>
        {steps.map((s) => (
          <li key={s.turn} className={`feed-${s.kind} ${s.seat === view.you ? "feed-you" : ""}`}>
            <span className="feed-text">{s.text}</span>
            {s.kind === "play" && s.p_lie !== null && (
              <span className={`badge ${s.p_lie >= 0.5 ? "badge-hot" : "badge-cool"}`}>{pct(s.p_lie)} bluff</span>
            )}
            {s.kind === "call" && (
              <span className={`badge ${s.lie ? "badge-hot" : "badge-cool"}`}>{s.lie ? "bluff" : "true"}</span>
            )}
          </li>
        ))}
      </ol>
    </div>
  );
}
