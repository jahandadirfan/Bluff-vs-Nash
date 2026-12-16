// Mirrors src/bluffnash/web/schema.py. Keep the two in step.

export type MoveKind = "play" | "call" | "pass";

export interface Move {
  kind: MoveKind;
  cards?: number[] | null;
  claim?: number | null;
}

export interface Step {
  turn: number;
  seat: number;
  kind: MoveKind;
  text: string;
  count: number;
  claim: number | null;
  p_lie: number | null;
  revealed: number[] | null;
  lie: boolean | null;
  taker: number | null;
  set_aside: boolean;
  finished: number[];
}

export interface Seat {
  seat: number;
  name: string;
  title: string;
  blurb: string;
  cards: number;
  place: number | null;
}

export interface Option {
  label: string;
  honest: boolean | null;
  move: Move;
  value: number;
  nash: number;
  mix: number;
}

export interface Advice {
  options: Option[];
  best: string;
  pick: Move;
  pick_label: string;
  weight: number;
  risk: number;
}

export interface View {
  players: number;
  you: number;
  shark: number;
  seats: Seat[];
  rank_names: string[];
  current: number;
  round_rank: number | null;
  last: { seat: number; count: number; claim: number } | null;
  pile: number;
  set_aside: number;
  turn: number;
  over: boolean;
  hand: number[];
  heat: number[][];
  p_lie: number | null;
  certain: boolean;
  dial: number;
  advice: Advice | null;
  feed: Step[];
}

export interface GameOut {
  id: string;
  view: View;
  steps: Step[];
}

export interface XPlay {
  turn: number;
  seat: number;
  count: number;
  claim: number;
  cards: number[];
  lie: boolean;
  oracle: number | null;
  shark: number | null;
  caller: number | null;
}

export interface XSeat {
  seat: number;
  name: string;
  plays: number;
  lies: number;
  lies_caught: number;
  calls: number;
  calls_right: number;
  place: number;
}

export interface XRay {
  plays: XPlay[];
  seats: XSeat[];
  places: number[];
  dealt: number[][];
}
