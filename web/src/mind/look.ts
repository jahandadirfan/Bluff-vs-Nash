import { useEffect, useRef, useState } from "react";

/** Red pulls towards a lie, blue towards honesty: a pair that stays apart for colour-blind eyes. */
export const LIE = [255, 84, 112] as const;
export const HONEST = [94, 200, 255] as const;

export const rgba = (c: readonly number[], a: number) => `rgba(${c[0]}, ${c[1]}, ${c[2]}, ${a})`;

/** A colour between honest and lie, through a neutral grey at 0.5. */
export function blend(p: number, alpha = 1) {
  const grey = [150, 158, 178];
  const end = p >= 0.5 ? LIE : HONEST;
  const t = Math.min(1, Math.abs(p - 0.5) * 2);
  return rgba(
    grey.map((g, i) => Math.round(g + (end[i] - g) * t)),
    alpha,
  );
}

/** The width of an element, kept up to date. */
export function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return { ref, width };
}

const still = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Runs from 0 to ``end`` each time ``key`` changes, and stays there. */
export function useSweep(key: string | null, end: number, ms: number) {
  const [at, setAt] = useState(end);
  useEffect(() => {
    if (key === null || still()) {
      setAt(end);
      return;
    }
    const start = performance.now();
    let frame = 0;
    const tick = (now: number) => {
      // a frame's timestamp can be earlier than ``start``: never go below 0
      const t = Math.min(1, Math.max(0, now - start) / ms);
      setAt(t * end);
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    setAt(0);
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [key, end, ms]);
  return at;
}

/** Sets a canvas up for the screen's pixel density and returns its context, cleared. */
export function surface(canvas: HTMLCanvasElement, width: number, height: number) {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const g = canvas.getContext("2d");
  if (!g) return null;
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, width, height);
  return g;
}

export const cardsText = (cards: number[], ranks: string[]) =>
  cards.flatMap((n, r) => Array.from({ length: n }, () => ranks[r])).join(" ");
