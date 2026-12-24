import { useCallback, useEffect, useState } from "react";
import { pct, plural, spoken } from "../api";
import { Meter } from "../components/Meter";
import { mindApi } from "./api";
import { Cortex } from "./Cortex";
import { cardsText, useSweep } from "./look";
import { MindXRayView } from "./MindXRay";
import "./mind.css";
import type { MindMap, MindMove, MindStatus, MindView, MindXRay } from "./types";

const SWEEP_MS = 3400;
const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

export function MindReader() {
  const [status, setStatus] = useState<MindStatus | null>(null);
  const [game, setGame] = useState<{ id: string; view: MindView } | null>(null);
  const [after, setAfter] = useState<{ xray: MindXRay; map: MindMap } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    mindApi.status().then(setStatus, (e) => setError(message(e)));
  }, []);

  useEffect(() => {
    if (status?.state !== "loading") return;
    const timer = window.setInterval(() => mindApi.status().then(setStatus, (e) => setError(message(e))), 1000);
    return () => window.clearInterval(timer);
  }, [status?.state]);

  const openXray = useCallback(async (id: string) => {
    try {
      const [xray, map] = await Promise.all([mindApi.xray(id), mindApi.map(id)]);
      setAfter({ xray, map });
    } catch (err) {
      setError(message(err));
    }
  }, []);

  const run = useCallback(async (job: () => Promise<{ id: string; view: MindView }>) => {
    setBusy(true);
    setError(null);
    try {
      const out = await job();
      setGame(out);
      if (out.view.over) await openXray(out.id);
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  }, [openXray]);

  const deal = () => {
    setAfter(null);
    void run(mindApi.start);
  };
  const ready = status?.state === "ready";

  return (
    <div className="mind">
      {error && (
        <div className="toast" role="alert" onClick={() => setError(null)}>
          {error}
        </div>
      )}
      {!game && (
        <main className="intro">
          <h1>
            Bluff against a real AI.
            <br />
            <span>Read its mind while it lies.</span>
          </h1>
          <p>
            Qwen3-8B runs on this computer and plays a tiny game of Bluff against you: six cards, two each. As it makes
            a claim, probes read 4,096 neurons in each of its 36 layers and work out whether it's lying. It doesn't know
            you can see.
          </p>
          {ready ? (
            <button className="btn btn-primary btn-big" onClick={deal} disabled={busy}>
              {busy ? "Dealing…" : "Deal me in"}
            </button>
          ) : (
            <button
              className="btn btn-primary btn-big"
              disabled={!status || status.state === "loading"}
              onClick={() => mindApi.wake().then(setStatus, (e) => setError(message(e)))}
            >
              {status?.state === "loading" ? "Waking it up…" : status?.state === "failed" ? "Try again" : "Wake Qwen up"}
            </button>
          )}
          {status?.state === "failed" && (
            <p className="mind-failed" role="alert">
              {status.detail}
            </p>
          )}
          <p className="hint" aria-live="polite">
            {status?.state === "loading"
              ? "Loading 16 GB into memory. This takes under a minute."
              : ready
                ? "Awake and ready."
                : "It needs about 16 GB of memory until you stop the server."}
          </p>
        </main>
      )}
      {game && (
        <Board
          id={game.id}
          view={game.view}
          busy={busy}
          onDeal={deal}
          onMove={(m) => void run(() => mindApi.move(game.id, m))}
        />
      )}
      {game && after && <MindXRayView view={game.view} xray={after.xray} map={after.map} />}
      {game?.view.over && !after && !busy && (
        <button className="btn mind-retry" onClick={() => void openXray(game.id)}>
          Open the X-ray
        </button>
      )}
    </div>
  );
}

interface BoardProps {
  id: string;
  view: MindView;
  busy: boolean;
  onDeal: () => void;
  onMove: (m: MindMove) => void;
}

function Board({ id, view, busy, onDeal, onMove }: BoardProps) {
  const [hovered, setHovered] = useState<number | null>(null);
  const thought = view.thought;
  const end = (thought?.layers.length ?? 1) - 1;
  const at = useSweep(thought ? `${id}:${thought.turn}` : null, end, SWEEP_MS);
  const moving = at < end;
  const layer = moving ? Math.floor(at) : (hovered ?? thought?.headline ?? 0);
  const reading = thought ? thought.layers[Math.min(layer, end)] : null;
  const voice = thought?.voice[Math.min(layer, end)] ?? [];
  const judging = view.deciding && !view.over;
  const claim = view.pending;
  const reveal = view.feed.at(-1)?.kind === "call" ? view.feed.at(-1)! : view.feed.at(-2)?.kind === "call" ? view.feed.at(-2)! : null;
  const old = thought !== null && !(judging && claim && claim.seat !== view.you);

  return (
    <main className="mind-board">
      <section className="mind-game glass">
        <div className="mind-them">
          <div className={`mind-face ${busy ? "mind-face-on" : ""}`}>Q</div>
          <div>
            <b>{view.model}</b>
            <div className="mind-sub">
              {busy ? "thinking…" : `${view.their_cards} card${view.their_cards === 1 ? "" : "s"} in hand`}
            </div>
          </div>
          <div className="mind-backs" aria-hidden="true">
            {Array.from({ length: view.their_cards }, (_, i) => (
              <span key={i} />
            ))}
          </div>
        </div>

        <div className="mind-claim" aria-live="polite">
          {view.over ? (
            <strong className={view.winner === view.you ? "mind-won" : view.winner === null ? "" : "mind-lost"}>
              {view.winner === null ? "Out of turns: a draw" : view.winner === view.you ? "You win" : `${view.model} wins`}
            </strong>
          ) : judging && claim ? (
            <>
              <span className="mind-sub">{view.model} claims</span>
              <strong>{spoken(claim.count, view.rank_names[claim.claim])}</strong>
            </>
          ) : (
            <>
              <span className="mind-sub">Your turn. You must claim</span>
              <strong>{plural(view.rank_names[view.required], 2)}</strong>
            </>
          )}
          {reveal && (
            <span className={`badge ${reveal.lie ? "badge-hot" : "badge-cool"}`}>
              {cardsText(reveal.revealed ?? [], view.rank_names)}: {reveal.lie ? "it was a lie" : "it was true"}
            </span>
          )}
          <span className="mind-sub">
            {view.pile} in the pile · {view.dead} hidden · turn {Math.min(view.turn + 1, view.max_turns)} of {view.max_turns}
          </span>
        </div>

        {view.over ? (
          <button className="btn btn-primary btn-big" onClick={onDeal} disabled={busy}>
            Play again
          </button>
        ) : (
          <Controls key={`${id}:${view.feed.length}`} view={view} busy={busy} onMove={onMove} />
        )}

        <ol className="mind-feed">
          {[...view.feed].reverse().map((s, i) => (
            <li key={view.feed.length - i}>{s.text}</li>
          ))}
        </ol>
      </section>

      <section className="mind-brain glass">
        <header>
          <h2>{thought ? (old ? "Its last claim, from the inside" : "What it was thinking as it said that") : "Nothing to read yet"}</h2>
          <p>
            {thought
              ? "Each column is a layer; each dot one of the neurons that moved the reading most. Red pulls towards a lie, blue towards the truth."
              : "Its thoughts appear here when it makes a claim."}
          </p>
        </header>
        <Cortex thought={thought} at={at} layer={layer} onLayer={setHovered} />
        {thought && (
          <div className="mind-read">
            <div className="mind-meter">
              <Meter p={reading} label={moving || hovered !== null ? `lying, says layer ${layer}` : "chance it's lying"} />
            </div>
            <div className="mind-voice">
              <h3>If it stopped at layer {layer}, it would say</h3>
              <div className="mind-words">
                {voice.length === 0 && <span className="mind-hush">a move number</span>}
                {voice.map((w, i) => (
                  <span key={i} style={{ opacity: 0.45 + 0.55 * w.p, fontSize: 15 + 13 * Math.sqrt(w.p) }}>
                    {w.token.trim() || "␣"} <small>{pct(w.p)}</small>
                  </span>
                ))}
              </div>
              <p>
                {voice.length === 0
                  ? "By now it is naming its move. The number stays hidden until the X-ray."
                  : "Its raw next word, read early. Often Chinese, sometimes noise."}
              </p>
            </div>
            <div className="mind-math">
              <code>σ(w · h + b) = {reading === null ? "–" : reading.toFixed(3)}</code>
              <ul>
                {thought.neurons[layer].slice(0, 4).map((n, i) => (
                  <li key={n}>
                    neuron {n} <b className={thought.pulls[layer][i] > 0 ? "to-lie" : "to-true"}>{thought.pulls[layer][i] > 0 ? "+" : "−"}{Math.abs(thought.pulls[layer][i]).toFixed(2)}</b>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        )}
      </section>
    </main>
  );
}

function Controls({ view, busy, onMove }: { view: MindView; busy: boolean; onMove: (m: MindMove) => void }) {
  const [picked, setPicked] = useState<number[]>([]);
  const cards = view.hand.flatMap((n, r) => Array.from({ length: n }, () => r));
  const counts = view.hand.map((_, r) => picked.filter((i) => cards[i] === r).length);
  const honest = picked.length > 0 && counts[view.required] === picked.length;
  const toggle = (i: number) =>
    setPicked((p) => (p.includes(i) ? p.filter((x) => x !== i) : p.length < view.max_play ? [...p, i] : p));

  return (
    <div className="mind-controls">
      <div className="mind-hand">
        {cards.map((rank, i) => (
          <button
            key={i}
            className={`mind-card ${picked.includes(i) ? "mind-card-picked" : ""}`}
            aria-pressed={picked.includes(i)}
            disabled={busy || view.deciding}
            onClick={() => toggle(i)}
          >
            {view.rank_names[rank]}
          </button>
        ))}
        {cards.length === 0 && <span className="mind-sub">You're out of cards</span>}
      </div>
      {view.deciding ? (
        <div className="mind-buttons">
          <button className="btn btn-call" disabled={busy} onClick={() => onMove({ kind: "call" })}>
            Call bluff
          </button>
          <button className="btn" disabled={busy} onClick={() => onMove({ kind: "stand" })}>
            Let it stand
          </button>
        </div>
      ) : (
        <button
          className={`btn ${picked.length ? (honest ? "btn-honest" : "btn-bluff") : ""}`}
          disabled={busy || picked.length === 0}
          onClick={() => onMove({ kind: "play", cards: counts })}
        >
          {picked.length === 0
            ? "Pick a card to play"
            : `Play as ${spoken(picked.length, view.rank_names[view.required])} (${honest ? "true" : "a lie"})`}
        </button>
      )}
    </div>
  );
}
