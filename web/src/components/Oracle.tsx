import { pct } from "../api";
import type { Move, Option, View } from "../types";

interface Props {
  view: View;
  busy: boolean;
  onDial: (dial: number) => void;
  onPreview: (move: Move) => void;
  onMove: (move: Move) => void;
}

function Heat({ view }: { view: View }) {
  const ranks = view.rank_names;
  return (
    <div className="heat">
      <div className="heat-row heat-head">
        <span className="heat-who" />
        {ranks.map((r) => (
          <span key={r} className="heat-rank">
            {r}
          </span>
        ))}
      </div>
      {view.heat.map((row, seat) => (
        <div key={seat} className={`heat-row ${seat === view.you ? "heat-you" : ""}`}>
          <span className="heat-who">{view.seats[seat].name}</span>
          {row.map((v, r) => (
            <span
              key={r}
              className="heat-cell"
              style={{ "--v": Math.min(v / 4, 1) } as React.CSSProperties}
              title={`${view.seats[seat].name}: ${v.toFixed(2)} × ${ranks[r]}`}
            >
              {v >= 0.95 ? Math.round(v) : v >= 0.15 ? "·" : ""}
            </span>
          ))}
        </div>
      ))}
    </div>
  );
}

function OptionRow({ option, best, onPreview }: { option: Option; best: number; onPreview: () => void }) {
  const width = `${Math.max(0, ((option.value + 1) / 2) * 100)}%`;
  return (
    <button className={`option ${option.mix > 0 ? "option-live" : ""}`} onClick={onPreview}>
      <span className="option-label">
        {option.honest === false && <span className="tag tag-bluff">bluff</span>}
        {option.honest === true && <span className="tag tag-true">true</span>}
        {option.label}
      </span>
      <span className="option-bar">
        <span className="option-fill" style={{ width, opacity: option.value === best ? 1 : 0.55 }} />
      </span>
      <span className="option-value">{option.value >= 0 ? "+" : ""}{option.value.toFixed(2)}</span>
      <span className="option-mix">{option.mix > 0 ? pct(option.mix) : ""}</span>
    </button>
  );
}

export function Oracle({ view, busy, onDial, onPreview, onMove }: Props) {
  const advice = view.advice;
  const best = advice ? Math.max(...advice.options.map((o) => o.value)) : 0;
  return (
    <aside className="oracle glass">
      <header className="oracle-head">
        <span className="eye">◉</span>
        <div>
          <h2>The Oracle</h2>
          <p>Your AI, thinking from your seat. It sees only what you see.</p>
        </div>
      </header>

      <section>
        <h3>Where it thinks the cards are</h3>
        <Heat view={view} />
        <p className="hint">Brighter = more copies. Your row is exact; the rest is card counting.</p>
      </section>

      <section>
        <h3>Nash ↔ Shark</h3>
        <div className="dial">
          <span>Nash</span>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={view.dial}
            disabled={busy || view.over}
            onChange={(e) => onDial(Number(e.target.value))}
            aria-label="Nash to Shark dial"
          />
          <span>Shark</span>
        </div>
        <p className="hint">
          Nash plays safe and is hard to exploit. Shark plays whatever scores best against these opponents.
        </p>
      </section>

      <section>
        <h3>Its advice</h3>
        {!advice && <p className="hint">{view.over ? "The game is over." : "Waiting for your turn…"}</p>}
        {advice && (
          <>
            <div className="pick">
              <div>
                <div className="pick-kicker">Play now</div>
                <div className="pick-move">{advice.pick_label}</div>
              </div>
              <button className="btn btn-primary" disabled={busy} onClick={() => onMove(advice.pick)}>
                Do it
              </button>
            </div>
            <div className="options">
              <div className="options-head">
                <span>Move</span>
                <span>Expected place score</span>
                <span />
                <span>Mix</span>
              </div>
              {advice.options.map((o) => (
                <OptionRow key={o.label} option={o} best={best} onPreview={() => onPreview(o.move)} />
              ))}
            </div>
            <p className="hint">
              Risk if your read on the table is wrong: <b>{advice.risk.toFixed(2)}</b> of a place score. Scores
              run from +1 (first) to −1 (last), from rollouts in {32} imagined deals.
            </p>
          </>
        )}
      </section>
    </aside>
  );
}
