import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import { Feed } from "./components/Feed";
import { expand, Hand } from "./components/Hand";
import { Oracle } from "./components/Oracle";
import { Table } from "./components/Table";
import { XRayView } from "./components/XRayView";
import { MindReader } from "./mind/MindReader";
import type { GameOut, Move, Step, View, XRay } from "./types";

const STEP_MS = { play: 1100, call: 1700, pass: 450 };

type Mode = "table" | "mind";

export default function App() {
  const [mode, setMode] = useState<Mode>(window.location.hash === "#mind" ? "mind" : "table");
  const [visited, setVisited] = useState(mode === "mind");
  const go = (next: Mode) => {
    if (next === "mind") setVisited(true);
    window.history.replaceState(null, "", next === "mind" ? "#mind" : window.location.pathname);
    setMode(next);
  };
  const [players, setPlayers] = useState(5);
  const [gameId, setGameId] = useState<string | null>(null);
  const [view, setView] = useState<View | null>(null);
  const [shown, setShown] = useState(0);
  const [live, setLive] = useState<Step | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<number[]>([]);
  const [claim, setClaim] = useState<number | null>(null);
  const [xray, setXray] = useState<XRay | null>(null);
  const timer = useRef<number | null>(null);

  /** Show the new state, playing the table's moves back one at a time. */
  const play = useCallback((out: GameOut, before: number) => {
    setGameId(out.id);
    setView(out.view);
    setSelected([]);
    setClaim(null);
    const queue = out.view.feed.slice(before);
    let i = 0;
    const next = () => {
      if (i >= queue.length) {
        setLive(null);
        setShown(out.view.feed.length);
        setBusy(false);
        return;
      }
      const step = queue[i++];
      setLive(step);
      setShown(before + i);
      timer.current = window.setTimeout(next, step.seat === out.view.you ? 300 : STEP_MS[step.kind]);
    };
    next();
  }, []);

  useEffect(() => () => void (timer.current && window.clearTimeout(timer.current)), []);

  const run = async (job: () => Promise<GameOut>, before: number) => {
    setBusy(true);
    setError(null);
    try {
      play(await job(), before);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setBusy(false);
    }
  };

  const newGame = () => {
    setXray(null);
    void run(() => api.start(players, view?.dial ?? 0.5), 0);
  };
  const move = (m: Move) => gameId && view && void run(() => api.move(gameId, m), view.feed.length);
  const dial = (d: number) => {
    if (!gameId || !view) return;
    setView({ ...view, dial: d });
    void api.dial(gameId, d).then((out) => setView(out.view)).catch((e: Error) => setError(e.message));
  };
  const preview = (m: Move) => {
    if (!view || m.kind !== "play" || !m.cards) return;
    const cards = expand(view.hand);
    const need = [...m.cards];
    const picks: number[] = [];
    cards.forEach((rank, i) => {
      if (need[rank] > 0) {
        need[rank]--;
        picks.push(i);
      }
    });
    setSelected(picks);
    if (view.round_rank === null) setClaim(m.claim ?? null);
  };
  const openXray = async () => {
    if (!gameId) return;
    try {
      setXray(await api.xray(gameId));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  useEffect(() => {
    if (view?.over && !busy && gameId) void openXray();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view?.over, busy]);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="brand-eye">◉</span> Glass Mind <b>Bluff</b>
        </div>
        <nav className="tabs" aria-label="Game">
          <button aria-pressed={mode === "table"} onClick={() => go("table")}>
            The table
          </button>
          <button aria-pressed={mode === "mind"} onClick={() => go("mind")}>
            Mind Reader
          </button>
        </nav>
        <div className="controls" hidden={mode === "mind"}>
          <label>
            Players
            <select value={players} onChange={(e) => setPlayers(Number(e.target.value))}>
              {[3, 4, 5, 6].map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </label>
          <button className="btn btn-primary" onClick={newGame} disabled={busy}>
            {view ? "New game" : "Deal me in"}
          </button>
          {view?.over && (
            <button className="btn" onClick={openXray}>
              X-ray
            </button>
          )}
        </div>
      </header>

      {visited && (
        <div hidden={mode !== "mind"}>
          <MindReader />
        </div>
      )}
      {mode === "table" && error && (
        <div className="toast" onClick={() => setError(null)}>
          {error}
        </div>
      )}

      {mode === "table" && !view && (
        <main className="intro">
          <h1>
            Play Bluff against AIs.
            <br />
            <span>Watch one think.</span>
          </h1>
          <p>
            Lay cards face down and claim what they are. Anyone can call you a liar. Beside you sits{" "}
            <b>the Oracle</b>, an AI that counts every card from your seat, rates every claim, and tells you what it
            would play. Across the table, <b>Shark</b> does the same against you.
          </p>
          <ul className="cast">
            <li>🦈 <b>Shark</b> the AI</li>
            <li><b>Maya</b> the Ghost</li>
            <li><b>Ali</b> the Honest</li>
            <li><b>Sam</b> the Sheriff</li>
            <li><b>Zoe</b> the Wildcard</li>
          </ul>
          <button className="btn btn-primary btn-big" onClick={newGame} disabled={busy}>
            Deal me in
          </button>
          <p className="hint">At the end, the X-ray turns every card face up: every lie, and who saw it coming.</p>
        </main>
      )}

      {mode === "table" && view && (
        <main className="board">
          <div className="play-col">
            <Table view={view} live={live} />
            <Hand
              view={view}
              selected={selected}
              claim={claim}
              busy={busy}
              onToggle={(i) => setSelected((s) => (s.includes(i) ? s.filter((x) => x !== i) : [...s, i]))}
              onClaim={setClaim}
              onMove={move}
            />
            <Feed view={view} shown={shown} />
          </div>
          <Oracle view={view} busy={busy} onDial={dial} onPreview={preview} onMove={move} />
        </main>
      )}

      {mode === "table" && xray && view && <XRayView view={view} xray={xray} onClose={() => setXray(null)} />}
    </div>
  );
}
