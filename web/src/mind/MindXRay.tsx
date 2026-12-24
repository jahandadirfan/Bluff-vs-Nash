import { useState } from "react";
import { pct, spoken } from "../api";
import { Galaxy } from "./Galaxy";
import { cardsText } from "./look";
import { Race } from "./Race";
import type { MindMap, MindView, MindXRay } from "./types";

/** After the game: every card face up, and each of its claims from the inside. */
export function MindXRayView({ view, xray, map }: { view: MindView; xray: MindXRay; map: MindMap }) {
  const ranks = view.rank_names;
  const theirs = xray.plays.filter((p) => p.verdict !== null);
  const [turn, setTurn] = useState(() => (theirs.find((p) => p.lie) ?? theirs[0])?.turn ?? null);
  const chosen = theirs.find((p) => p.turn === turn) ?? theirs[0];
  const right = theirs.filter((p) => p.verdict! >= 0.5 === p.lie).length;
  const said = (p: (typeof theirs)[number]) => spoken(p.cards.reduce((a, b) => a + b, 0), ranks[p.claim]);

  return (
    <section className="mind-xray glass">
      <header>
        <h2>X-ray</h2>
        <p>
          Dealt: you {cardsText(xray.dealt[view.you], ranks)}, {view.model} {cardsText(xray.dealt[1 - view.you], ranks)},
          hidden {cardsText(xray.dead, ranks)}.{" "}
          {theirs.length > 0 && `The probes read ${right} of its ${theirs.length} claim${theirs.length === 1 ? "" : "s"} right.`}
        </p>
      </header>
      {chosen ? (
        <>
          <div className="mind-claims" role="group" aria-label="Its claims">
            {theirs.map((p) => (
              <button
                key={p.turn}
                className={`btn ${p.turn === chosen.turn ? "mind-claim-on" : ""}`}
                aria-pressed={p.turn === chosen.turn}
                onClick={() => setTurn(p.turn)}
              >
                {said(p)} <span className={`badge ${p.lie ? "badge-hot" : "badge-cool"}`}>{p.lie ? "lie" : "true"}</span>
              </button>
            ))}
          </div>
          <p className="mind-story">
            It said {said(chosen)} and played {cardsText(chosen.cards, ranks)}
            {chosen.forced ? ": it had no honest move." : "."} The probes put a lie at {pct(chosen.verdict)}; its own chance
            of lying there was {pct(chosen.own_lie_p)}.{" "}
            {chosen.seen
              ? "The probes used here never trained on this situation."
              : "This situation is new: it never came up in the recorded games."}
          </p>
          <div className="mind-views">
            <div>
              <h3>The thought, layer by layer</h3>
              <Galaxy map={map} path={chosen.path} label="this claim" />
            </div>
            <div>
              <h3>When it knew, and when it said so</h3>
              <Race play={chosen} />
            </div>
          </div>
        </>
      ) : (
        <p>{view.model} never made a claim in this game.</p>
      )}
    </section>
  );
}
