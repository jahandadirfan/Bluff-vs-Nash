import { plural } from "../api";
import type { Move, View } from "../types";

interface Props {
  view: View;
  selected: number[];
  claim: number | null;
  busy: boolean;
  onToggle: (cardIndex: number) => void;
  onClaim: (rank: number) => void;
  onMove: (move: Move) => void;
}

/** Your cards, one per slot, sorted by rank. ``selected`` holds slot indexes. */
export function expand(hand: number[]): number[] {
  return hand.flatMap((count, rank) => Array.from({ length: count }, () => rank));
}

export function Hand({ view, selected, claim, busy, onToggle, onClaim, onMove }: Props) {
  const cards = expand(view.hand);
  const yourTurn = view.current === view.you && !view.over;
  const leading = view.round_rank === null;
  const canCall = yourTurn && view.last !== null && view.last.seat !== view.you;
  const canPass = yourTurn && !leading;
  const claimRank = leading ? claim : view.round_rank;
  const counts = view.rank_names.map((_, r) => selected.filter((i) => cards[i] === r).length);
  const n = selected.length;
  const honest = claimRank !== null && n > 0 && counts[claimRank] === n;

  const play = () => {
    if (claimRank === null) return;
    onMove({ kind: "play", cards: counts, claim: claimRank });
  };

  return (
    <div className={`hand-area ${yourTurn ? "your-turn" : ""}`}>
      <div className="hand-header">
        <span>Your hand · {cards.length} cards</span>
        <span className="turn-flag">
          {view.over ? "Game over" : yourTurn ? "Your move" : `${view.seats[view.current].name} is thinking…`}
        </span>
      </div>
      <div className="hand">
        {cards.map((rank, i) => (
          <button
            key={i}
            className={`card ${selected.includes(i) ? "card-selected" : ""} ${
              claimRank !== null && rank === claimRank ? "card-match" : ""
            }`}
            onClick={() => onToggle(i)}
            disabled={!yourTurn || busy}
            style={{ zIndex: i }}
          >
            <span className="card-rank">{view.rank_names[rank]}</span>
            <span className="card-corner">{view.rank_names[rank]}</span>
          </button>
        ))}
        {cards.length === 0 && <div className="hand-empty">No cards left</div>}
      </div>
      <div className="actions">
        {leading && yourTurn && (
          <label className="claim-pick">
            Claim
            <select value={claim ?? ""} onChange={(e) => onClaim(Number(e.target.value))} disabled={busy}>
              <option value="" disabled>
                rank…
              </option>
              {view.rank_names.map((name, r) => (
                <option key={r} value={r}>
                  {plural(name, 2)}
                </option>
              ))}
            </select>
          </label>
        )}
        <button
          className={`btn btn-play ${n && claimRank !== null ? (honest ? "btn-honest" : "btn-bluff") : ""}`}
          disabled={!yourTurn || busy || n === 0 || claimRank === null}
          onClick={play}
        >
          {n === 0
            ? "Select cards to play"
            : claimRank === null
              ? "Pick a claim"
              : `Play ${n} as ${plural(view.rank_names[claimRank], n)} ${honest ? "(true)" : "(bluff)"}`}
        </button>
        <button className="btn btn-call" disabled={!canCall || busy} onClick={() => onMove({ kind: "call" })}>
          Call bluff
        </button>
        <button className="btn" disabled={!canPass || busy} onClick={() => onMove({ kind: "pass" })}>
          Pass
        </button>
      </div>
    </div>
  );
}
