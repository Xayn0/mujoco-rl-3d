import type { RefObject } from 'react';
import { Trophy } from 'lucide-react';
import { ALGO_ARENA_LANES } from '../../rl/algoArena';
import { ROBOT_META_3D, type RobotId3D } from '../../types/rl3d';
import type { HudEls, LeaderboardRowEls } from './hud';

export type PolicyBadgeTone = 'champion' | 'baseline' | 'milestone' | 'training' | 'story' | 'arena';

export interface PolicyBadge {
  label: string;
  tone: PolicyBadgeTone;
}

const BADGE_TONE_CLASSES: Record<PolicyBadgeTone, string> = {
  champion: 'border-emerald-400/45 bg-emerald-500/15 text-emerald-200',
  baseline: 'border-amber-400/45 bg-amber-500/15 text-amber-200',
  training: 'border-fuchsia-400/45 bg-fuchsia-500/15 text-fuchsia-200',
  story: 'border-violet-400/45 bg-violet-500/15 text-violet-200',
  arena: 'border-sky-400/45 bg-sky-500/15 text-sky-200',
  milestone: 'border-cyan-400/45 bg-cyan-500/15 text-cyan-200',
};

function badgeDotClass(isTraining: boolean, tone: PolicyBadgeTone): string {
  if (isTraining) return 'animate-pulse bg-fuchsia-400';
  if (tone === 'baseline') return 'bg-amber-400';
  if (tone === 'story') return 'animate-pulse bg-violet-400';
  return 'bg-emerald-400';
}

const READOUTS = [
  { key: 'distance', testId: 'hud-distance', label: 'Distance', border: 'border-cyan-400/25', text: 'text-cyan-300' },
  { key: 'speed', testId: 'hud-speed', label: 'Speed', border: 'border-sky-400/25', text: 'text-sky-300' },
  { key: 'returnScore', testId: 'hud-return', label: 'Return', border: 'border-emerald-400/25', text: 'text-emerald-300' },
  { key: 'iteration', testId: 'hud-iteration', label: 'Iter', border: 'border-violet-400/25', text: 'text-violet-300' },
] as const;

export interface StageHudProps {
  robot: RobotId3D;
  policyBadge: PolicyBadge;
  isTraining: boolean;
  arenaActive: boolean;
  /** Elements the render loop writes into; StageHud only renders empty spans and registers them. */
  hudEls: RefObject<HudEls>;
  leaderRows: RefObject<LeaderboardRowEls[]>;
}

/** Top overlay: telemetry pills, policy badge, robot status and the live arena leaderboard. */
export function StageHud({ robot, policyBadge, isTraining, arenaActive, hudEls, leaderRows }: StageHudProps) {
  return (
    <div className="pointer-events-none absolute top-3 left-3 right-3 flex flex-wrap items-start justify-between gap-2">
      <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
        {READOUTS.map((r) => (
          <div
            key={r.key}
            data-testid={r.testId}
            className={`rounded-lg border ${r.border} bg-[#060913]/80 px-2.5 py-1.5 backdrop-blur-md`}
          >
            <div className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">{r.label}</div>
            <span
              ref={(el) => {
                hudEls.current[r.key] = el;
              }}
              className={`block font-mono text-sm font-bold ${r.text} tabular-nums`}
            />
          </div>
        ))}
      </div>

      <div className="flex flex-col items-end gap-1.5">
        <div
          data-testid="hud-policy-badge"
          className={`flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold backdrop-blur-md ${BADGE_TONE_CLASSES[policyBadge.tone]}`}
        >
          <span className={`h-2 w-2 rounded-full ${badgeDotClass(isTraining, policyBadge.tone)}`} />
          <span>{policyBadge.label}</span>
        </div>
        <div className="rounded-md border border-white/10 bg-[#060913]/70 px-2 py-0.5 text-[10px] font-medium text-slate-300 backdrop-blur-md">
          {ROBOT_META_3D[robot].name} ·{' '}
          <span
            ref={(el) => {
              hudEls.current.status = el;
            }}
          />
        </div>

        {arenaActive && (
          <div
            data-testid="algo-leaderboard"
            className="min-w-[178px] rounded-xl border border-sky-400/30 bg-[#060913]/85 p-2 backdrop-blur-md"
          >
            <div className="mb-1 flex items-center gap-1 text-[10px] font-bold tracking-wider text-slate-300 uppercase">
              <Trophy className="h-3 w-3 text-amber-300" />
              <span>3-Algo Race · Live</span>
            </div>
            {ALGO_ARENA_LANES.map((lane, i) => (
              <div
                key={lane.algorithm}
                data-testid={`algo-leaderboard-row-${i + 1}`}
                ref={(el) => {
                  leaderRows.current[i].row = el;
                }}
                className="flex items-center justify-between gap-3 font-mono text-[11px] font-bold tabular-nums"
              >
                <span
                  ref={(el) => {
                    leaderRows.current[i].label = el;
                  }}
                />
                <span
                  ref={(el) => {
                    leaderRows.current[i].distance = el;
                  }}
                />
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
