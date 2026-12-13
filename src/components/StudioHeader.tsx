import { Cpu, Github, Volume2, VolumeX } from 'lucide-react';
import { ROBOT_TABS } from '../app/presetConfig';
import type { RobotId3D } from '../types/rl3d';

const REPO_URL = 'https://github.com/Xayn0/mujoco-rl-3d';

export interface StudioHeaderProps {
  robot: RobotId3D;
  onSelectRobot: (robot: RobotId3D) => void;
  muted: boolean;
  onToggleSound: () => void;
}

/** Sticky header: project title, robot tabs, sound toggle and source link. */
export function StudioHeader({ robot, onSelectRobot, muted, onToggleSound }: StudioHeaderProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-cyan-500/15 bg-[#060913]/90 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-2.5 px-3 py-2.5 sm:px-5">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-cyan-400/40 bg-gradient-to-br from-cyan-500/25 to-violet-600/25">
            <Cpu className="h-4 w-4 text-cyan-300" />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="truncate text-sm font-extrabold tracking-tight text-white sm:text-base">MuJoCo RL 3D</h1>
              <span className="rounded-full border border-cyan-400/35 bg-cyan-500/10 px-2 py-0.5 text-[10px] font-bold tracking-wide text-cyan-300">
                MuJoCo 4.1 WASM
              </span>
            </div>
            <p className="hidden text-[11px] text-slate-400 sm:block">
              Evolution-strategies policy search (ARS · Sep-CMA-ES · OpenAI-ES) on articulated robots in real MuJoCo physics
            </p>
          </div>
        </div>

        <nav aria-label="3D Robots" className="flex flex-wrap items-center gap-1 rounded-xl border border-white/10 bg-[#0a1020] p-1">
          {ROBOT_TABS.map((tab) => {
            const active = robot === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                data-testid={`robot-tab-${tab.id}`}
                aria-pressed={active}
                onClick={() => onSelectRobot(tab.id)}
                className={`rounded-lg px-2.5 py-1.5 text-xs font-bold transition ${
                  active
                    ? 'bg-gradient-to-r from-cyan-500/30 to-sky-500/25 text-cyan-100 ring-1 ring-cyan-400/50'
                    : 'text-slate-300 hover:bg-white/10 hover:text-white'
                }`}
              >
                {tab.shortName}
              </button>
            );
          })}
        </nav>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            data-testid="btn-sound-toggle"
            aria-pressed={!muted}
            aria-label={muted ? 'Unmute sound effects' : 'Mute sound effects'}
            onClick={onToggleSound}
            className={`flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition ${
              muted
                ? 'border-white/15 bg-white/5 text-slate-400 hover:text-slate-200'
                : 'border-cyan-400/50 bg-cyan-500/20 text-cyan-200'
            }`}
          >
            {muted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
            <span>{muted ? 'SFX Off' : 'SFX On'}</span>
          </button>
          <a
            href={REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-white/5 px-2 py-1.5 text-[11px] font-medium text-slate-300 transition hover:border-cyan-400/40 hover:text-cyan-200"
          >
            <Github className="h-3.5 w-3.5" />
            <span>Source</span>
          </a>
        </div>
      </div>
    </header>
  );
}
