import { pct, plural } from "../api";
import type { View, XRay } from "../types";

function cardsText(cards: number[], ranks: string[]) {
  return cards.flatMap((n, r) => Array.from({ length: n }, () => ranks[r])).join(" ");
}

export function XRayView({ view, xray, onClose }: { view: View; xray: XRay; onClose: () => void }) {
  const ranks = view.rank_names;
  const name = (seat: number) => view.seats[seat].name;
  const theirs = xray.plays.filter((p) => p.seat !== view.you);
  const liesAtYou = theirs.filter((p) => p.lie);
  const youCaught = liesAtYou.filter((p) => p.caller === view.you).length;
  const rated = theirs.filter((p) => p.oracle !== null);
  const oracleRight = rated.filter((p) => (p.oracle! >= 0.5) === p.lie).length;
  const sharkRated = xray.plays.filter((p) => p.shark !== null);
  const sharkRight = sharkRated.filter((p) => (p.shark! >= 0.5) === p.lie).length;
  const you = xray.seats[view.you];

  return (
    <div className="xray-backdrop" onClick={onClose}>
      <div className="xray glass" onClick={(e) => e.stopPropagation()}>
        <header className="xray-head">
          <div>
            <div className="pick-kicker">X-ray · every face-down card</div>
            <h2>You finished #{you.place} of {view.players}</h2>
          </div>
          <button className="btn" onClick={onClose}>
            Close
          </button>
        </header>

        <div className="stats">
          <div className="stat">
            <b>{liesAtYou.length}</b>
            <span>lies told by the others</span>
          </div>
          <div className="stat">
            <b>{youCaught}</b>
            <span>caught by you</span>
          </div>
          <div className="stat">
            <b>
              {oracleRight}/{rated.length}
            </b>
            <span>Oracle reads right</span>
          </div>
          <div className="stat">
            <b>
              {sharkRight}/{sharkRated.length}
            </b>
            <span>Shark reads right</span>
          </div>
        </div>

        <table className="xray-seats">
          <thead>
            <tr>
              <th>Place</th>
              <th>Player</th>
              <th>Plays</th>
              <th>Lies</th>
              <th>Lies caught</th>
              <th>Calls right</th>
            </tr>
          </thead>
          <tbody>
            {[...xray.seats].sort((a, b) => a.place - b.place).map((s) => (
              <tr key={s.seat} className={s.seat === view.you ? "row-you" : ""}>
                <td>#{s.place}</td>
                <td>{s.name}</td>
                <td>{s.plays}</td>
                <td>{s.lies}</td>
                <td>{s.lies_caught}</td>
                <td>
                  {s.calls_right}/{s.calls}
                </td>
              </tr>
            ))}
          </tbody>
        </table>

        <h3>Every play, face up</h3>
        <ol className="timeline">
          {xray.plays.map((p) => (
            <li key={p.turn} className={p.lie ? "tl-lie" : "tl-true"}>
              <span className="tl-who">{name(p.seat)}</span>
              <span className="tl-claim">
                claimed {p.count} {plural(ranks[p.claim], p.count)}
              </span>
              <span className="tl-cards">{cardsText(p.cards, ranks)}</span>
              <span className={`badge ${p.lie ? "badge-hot" : "badge-cool"}`}>{p.lie ? "LIE" : "true"}</span>
              <span className="tl-ai" title="Oracle (your AI) / Shark">
                {[p.oracle !== null && `Oracle ${pct(p.oracle)}`, p.shark !== null && `Shark ${pct(p.shark)}`]
                  .filter(Boolean)
                  .join(" · ")}
              </span>
              <span className="tl-call">{p.caller !== null ? `called by ${name(p.caller)}` : ""}</span>
            </li>
          ))}
        </ol>
      </div>
    </div>
  );
}
