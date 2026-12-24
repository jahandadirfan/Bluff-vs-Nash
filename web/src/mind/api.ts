import { call } from "../api";
import type { MindGameOut, MindMap, MindMove, MindStatus, MindXRay } from "./types";

export const mindApi = {
  status: () => call<MindStatus>("/api/mind"),
  wake: () => call<MindStatus>("/api/mind", { method: "POST" }),
  start: () => call<MindGameOut>("/api/mind/games", { method: "POST", body: "{}" }),
  move: (id: string, move: MindMove) =>
    call<MindGameOut>(`/api/mind/games/${id}/moves`, { method: "POST", body: JSON.stringify(move) }),
  xray: (id: string) => call<MindXRay>(`/api/mind/games/${id}/xray`),
  map: (id: string) => call<MindMap>(`/api/mind/games/${id}/map`),
};
