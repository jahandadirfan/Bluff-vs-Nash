import type { GameOut, Move, XRay } from "./types";

export async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!response.ok) {
    let message = `Server error (${response.status})`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") message = body.detail;
    } catch {
      /* keep the generic message */
    }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

export const api = {
  start: (players: number, dial: number) =>
    call<GameOut>("/api/games", { method: "POST", body: JSON.stringify({ players, dial }) }),
  move: (id: string, move: Move) =>
    call<GameOut>(`/api/games/${id}/moves`, { method: "POST", body: JSON.stringify(move) }),
  dial: (id: string, dial: number) =>
    call<GameOut>(`/api/games/${id}/dial`, { method: "PUT", body: JSON.stringify({ dial }) }),
  xray: (id: string) => call<XRay>(`/api/games/${id}/xray`),
};

export const pct = (p: number | null | undefined) =>
  p === null || p === undefined ? "–" : `${Math.round(p * 100)}%`;

export const plural = (rank: string, count: number) => (count === 1 ? rank : `${rank}s`);

const WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight"];

/** A claim as said at the table: “two 7s”. */
export const spoken = (count: number, rank: string) => `\u201c${WORDS[count] ?? count} ${plural(rank, count)}\u201d`;
