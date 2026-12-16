import { plural, spoken } from "../api";
import type { Step, View } from "../types";
import { Meter } from "./Meter";

const AVATAR_HUES = [190, 40, 330, 140, 270, 15];

function seatPosition(index: number, opponents: number) {
  // Opponents sit on the far arc of the oval, left to right.
  const start = 200;
  const end = 340;
  const angle = opponents === 1 ? 270 : start + ((end - start) * index) / (opponents - 1);
  const rad = (angle * Math.PI) / 180;
  return { left: `${50 + 43 * Math.cos(rad)}%`, top: `${54 + 46 * Math.sin(rad)}%` };
}

export function Table({ view, live }: { view: View; live: Step | null }) {
  const opponents = view.seats.filter((s) => s.seat !== view.you);
  const ranks = view.rank_names;
  const lastSeat = view.last ? view.seats[view.last.seat].name : null;
  const meterP = live ? live.p_lie : view.last && view.last.seat !== view.you ? view.p_lie : null;
  const meterLabel = live
    ? live.kind === "play" && live.seat !== view.you
      ? `Oracle: ${view.seats[live.seat].name} is bluffing`
      : "Oracle bluff meter"
    : "Oracle: chance it's a bluff";

  return (
    <div className="table">
      <div className="felt" />
      {opponents.map((seat, i) => {
        const active = view.current === seat.seat && !view.over;
        const speaking = live?.seat === seat.seat;
        return (
          <div
            key={seat.seat}
            className={`seat ${active ? "seat-active" : ""} ${speaking ? "seat-speaking" : ""} ${
              seat.place ? "seat-done" : ""
            }`}
            style={seatPosition(i, opponents.length)}
            title={seat.blurb}
          >
            <div className="avatar" style={{ "--hue": AVATAR_HUES[seat.seat % 6] } as React.CSSProperties}>
              {seat.seat === view.shark ? "🦈" : seat.name[0]}
            </div>
            <div className="seat-name">
              {seat.name} <span className="seat-title">{seat.title}</span>
            </div>
            <div className="card-backs" aria-label={`${seat.cards} cards`}>
              {Array.from({ length: Math.min(seat.cards, 14) }).map((_, k) => (
                <span key={k} className="card-back" style={{ left: `${k * 5}px` }} />
              ))}
              <span className="card-count">{seat.cards}</span>
            </div>
            {seat.place && <div className="place">#{seat.place}</div>}
          </div>
        );
      })}

      <div className="center">
        <div className="round-label">
          {view.over
            ? "Game over"
            : view.round_rank === null
              ? `${view.seats[view.current].name === "You" ? "Your" : view.seats[view.current].name + "'s"} lead`
              : `Round of ${plural(ranks[view.round_rank], 2)}`}
        </div>
        <div className="pile">
          {Array.from({ length: Math.min(view.pile, 10) }).map((_, k) => (
            <span
              key={k}
              className="pile-card"
              style={{ transform: `translate(${(k % 3) * 3 - 3}px, ${-k * 2}px) rotate(${(k * 37) % 21 - 10}deg)` }}
            />
          ))}
          <span className="pile-count">{view.pile ? `${view.pile} in the stack` : "no stack"}</span>
        </div>
        <div className={`ticker ${live ? `ticker-${live.kind}` : ""}`}>
          {live
            ? live.text
            : view.last
              ? `${lastSeat} claimed ${spoken(view.last.count, ranks[view.last.claim])}`
              : " "}
        </div>
        <Meter p={meterP} certain={!live && view.certain} label={meterLabel} />
        {live?.kind === "call" && (
          <div className={`verdict ${live.lie ? "verdict-lie" : "verdict-true"}`}>
            {live.lie ? "BLUFF!" : "TRUE"}
          </div>
        )}
      </div>
    </div>
  );
}
