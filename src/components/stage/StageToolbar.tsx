import { Camera, Crosshair, Flame, Hand, Orbit, Sparkles, Video } from 'lucide-react';
import type { CameraMode3D, PerturbTool3D } from '../../types/rl3d';

const CAMERA_MODES = [
  { id: 'chase', label: 'Chase', icon: Video },
  { id: 'hero', label: 'Hero', icon: Camera },
  { id: 'side', label: 'Side', icon: Sparkles },
  { id: 'orbit', label: 'Orbit', icon: Orbit },
] as const;

const IDLE_BUTTON = 'text-slate-300 hover:bg-white/10 hover:text-white';
const BUTTON_BASE = 'flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition';

export interface StageToolbarProps {
  cameraMode: CameraMode3D;
  onCameraModeChange: (mode: CameraMode3D) => void;
  perturbTool: PerturbTool3D;
  onPerturbToolChange: (tool: PerturbTool3D) => void;
  onQuickFireBall: () => void;
  watermark: string;
}

/** Bottom overlay: camera framing selector, perturbation tool switcher and quick ball launch. */
export function StageToolbar({
  cameraMode,
  onCameraModeChange,
  perturbTool,
  onPerturbToolChange,
  onQuickFireBall,
  watermark,
}: StageToolbarProps) {
  return (
    <div className="absolute bottom-3 left-3 right-3 flex flex-wrap items-end justify-between gap-2">
      <div className="flex flex-wrap items-center gap-1 rounded-xl border border-white/10 bg-[#060913]/82 p-1 backdrop-blur-md">
        {CAMERA_MODES.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            data-testid={`cam-${id}`}
            onClick={() => onCameraModeChange(id)}
            className={`${BUTTON_BASE} ${
              cameraMode === id ? 'bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-400/50' : IDLE_BUTTON
            }`}
          >
            <Icon className="h-3.5 w-3.5" />
            <span>{label}</span>
          </button>
        ))}
      </div>

      <div className="flex flex-wrap items-center gap-1.5">
        <div className="flex items-center gap-1 rounded-xl border border-white/10 bg-[#060913]/82 p-1 backdrop-blur-md">
          <button
            type="button"
            data-testid="tool-cannon"
            onClick={() => onPerturbToolChange('cannon')}
            className={`${BUTTON_BASE} ${
              perturbTool === 'cannon' ? 'bg-orange-500/25 text-orange-200 ring-1 ring-orange-400/50' : IDLE_BUTTON
            }`}
          >
            <Crosshair className="h-3.5 w-3.5" />
            <span>Cannon</span>
          </button>
          <button
            type="button"
            data-testid="tool-tug"
            onClick={() => onPerturbToolChange('tug')}
            className={`${BUTTON_BASE} ${
              perturbTool === 'tug' ? 'bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-400/50' : IDLE_BUTTON
            }`}
          >
            <Hand className="h-3.5 w-3.5" />
            <span>Spring Tug</span>
          </button>
        </div>

        <button
          type="button"
          data-testid="btn-fire-ball"
          onClick={onQuickFireBall}
          className="flex items-center gap-1.5 rounded-xl border border-orange-400/40 bg-gradient-to-r from-orange-500/30 to-rose-500/30 px-3 py-2 text-xs font-bold text-orange-100 shadow-lg backdrop-blur-md transition hover:from-orange-500/45 hover:to-rose-500/45 active:scale-95"
        >
          <Flame className="h-3.5 w-3.5 text-orange-300" />
          <span>Fire Ball</span>
        </button>

        {watermark && (
          <div className="pointer-events-none hidden rounded-lg border border-white/10 bg-[#060913]/70 px-2 py-1 font-mono text-[11px] font-semibold text-cyan-300/80 backdrop-blur-md sm:block">
            {watermark}
          </div>
        )}
      </div>
    </div>
  );
}
