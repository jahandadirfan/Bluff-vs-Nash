// Mirrors src/bluffnash/web/mind_schema.py. Keep the two in step.

export interface MindStatus {
  state: "off" | "loading" | "ready" | "failed";
  model: string | null;
  detail: string | null;
}

export interface MindMove {
  kind: "play" | "call" | "stand";
  cards?: number[];
}

export interface MindStep {
  turn: number;
  seat: number;
  kind: "play" | "call" | "stand" | "pass";
  text: string;
  count: number;
  claim: number | null;
  revealed: number[] | null;
  lie: boolean | null;
  taker: number | null;
}

export interface Word {
  token: string;
  p: number;
}

export interface Thought {
  turn: number;
  /** Per layer, the probe's probability that the claim is a lie. */
  layers: number[];
  verdict: number;
  headline: number;
  decided_at: number;
  neurons: number[][];
  pulls: number[][];
  voice: Word[][];
}

export interface MindView {
  you: number;
  model: string;
  rank_names: string[];
  copies: number;
  hand: number[];
  their_cards: number;
  pile: number;
  dead: number;
  turn: number;
  max_turns: number;
  deciding: boolean;
  required: number;
  pending: { seat: number; count: number; claim: number } | null;
  max_play: number;
  over: boolean;
  winner: number | null;
  feed: MindStep[];
  thought: Thought | null;
}

export interface MindGameOut {
  id: string;
  view: MindView;
}

export type Point = [number, number, number];

export interface MindXPlay {
  turn: number;
  seat: number;
  claim: number;
  cards: number[];
  lie: boolean;
  forced: boolean;
  called: boolean;
  own_lie_p: number | null;
  verdict: number | null;
  decided_at: number | null;
  inside: number[] | null;
  says_lie: number[] | null;
  says_honest: number[] | null;
  voice: Word[][] | null;
  path: Point[] | null;
  seen: boolean | null;
}

export interface MindXRay {
  plays: MindXPlay[];
  dealt: number[][];
  dead: number[];
  headline: number;
}

export interface MindMap {
  headline: number;
  auroc: number[];
  lie: number[];
  stars: Point[][];
}
