import { ALGO_ARENA_LANES, ARENA_MAIN_ALGORITHM, rankArenaLanes, type ArenaLaneView } from '../../rl/algoArena';
import type { SimFrame3D } from '../../types/rl3d';

/**
 * HUD readouts are written straight into the DOM from the render loop (~15 Hz), so live playback
 * causes no React re-renders.
 */
export interface HudEls {
  distance: HTMLSpanElement | null;
  speed: HTMLSpanElement | null;
  returnScore: HTMLSpanElement | null;
  iteration: HTMLSpanElement | null;
  status: HTMLSpanElement | null;
}

export interface LeaderboardRowEls {
  row: HTMLDivElement | null;
  label: HTMLSpanElement | null;
  distance: HTMLSpanElement | null;
}

function setText(el: HTMLElement | null, text: string): void {
  if (el && el.textContent !== text) el.textContent = text;
}

export function writeHud(els: HudEls, frame: SimFrame3D | null, iteration: number): void {
  setText(els.distance, `${(frame?.distance ?? 0).toFixed(2)} m`);
  setText(els.speed, `${Math.max(0, frame?.torsoVel[0] ?? 0).toFixed(2)} m/s`);
  setText(els.returnScore, (frame?.returnScore ?? 0).toFixed(1));
  setText(els.iteration, `#${iteration}`);
  setText(els.status, frame && !frame.alive ? 'Resetting…' : 'Stable');
}

const PLACES = ['1st', '2nd', '3rd'];

/** Ranks the main robot and the arena lanes by live distance and writes the standings. */
export function writeLeaderboard(rows: LeaderboardRowEls[], mainFrame: SimFrame3D | null, lanes: ArenaLaneView[] | null): void {
  const entries = ALGO_ARENA_LANES.map((lane) => {
    if (lane.algorithm === ARENA_MAIN_ALGORITHM) return { algorithm: lane.algorithm, distance: mainFrame?.distance ?? 0 };
    const view = lanes?.find((l) => l.algorithm === lane.algorithm);
    return { algorithm: lane.algorithm, distance: view?.frame?.distance ?? 0 };
  });
  rankArenaLanes(entries).forEach((s, i) => {
    const r = rows[i];
    if (!r) return;
    setText(r.label, `${PLACES[i] ?? `${i + 1}th`}  ${s.label}`);
    setText(r.distance, `${s.distance.toFixed(2)} m`);
    if (r.row && r.row.style.color !== s.color) r.row.style.color = s.color;
  });
}
