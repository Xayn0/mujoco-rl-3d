import { useEffect, useRef, useState, type ChangeEvent } from 'react';
import {
  GRAVITY_PRESETS_3D,
  PLAYBACK_SPEEDS_3D,
  type Algorithm3DId,
  type RL3DConfig,
  type Terrain3DId,
} from '../types/rl3d';
import {
  Clapperboard,
  Download,
  FastForward,
  Flag,
  GitCompare,
  Gauge,
  Globe2,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';

export interface ControlPanelProps {
  config: RL3DConfig;
  isTraining: boolean;
  isBursting: boolean;
  burstProgress: { completed: number; total: number } | null;
  useBaseline: boolean;
  workerBusy: boolean;
  storyActive: boolean;
  arenaActive: boolean;
  playbackSpeed: number;
  onToggleStory: () => void;
  onToggleArena: () => void;
  onPlaybackSpeedChange: (speed: number) => void;
  onLoadPreset: () => void;
  onToggleBaseline: () => void;
  onToggleTrainLive: () => void;
  onTurboBurst: () => void;
  onResetEpisode: () => void;
  onResetTraining: () => void;
  onConfigPatch: (patch: Partial<RL3DConfig>) => void;
  onExportPolicy: () => void;
  onImportPolicyText: (jsonText: string) => void;
}

export function ControlPanel({
  config,
  isTraining,
  isBursting,
  burstProgress,
  useBaseline,
  workerBusy,
  storyActive,
  arenaActive,
  playbackSpeed,
  onToggleStory,
  onToggleArena,
  onPlaybackSpeedChange,
  onLoadPreset,
  onToggleBaseline,
  onToggleTrainLive,
  onTurboBurst,
  onResetEpisode,
  onResetTraining,
  onConfigPatch,
  onExportPolicy,
  onImportPolicyText,
}: ControlPanelProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [gravityDraft, setGravityDraft] = useState(config.gravity);

  useEffect(() => {
    setGravityDraft(config.gravity);
  }, [config.gravity]);

  const commitGravity = (val: number) => {
    if (Number.isFinite(val) && Math.abs(val - config.gravity) > 1e-4) {
      onConfigPatch({ gravity: val });
    }
  };

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        onImportPolicyText(reader.result);
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  return (
    <div className="studio-panel rounded-2xl p-3.5 space-y-3.5">
      {/* Show modes: Evolution Story replay + live 3-algorithm race */}
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          data-testid="btn-evolution-story"
          aria-pressed={storyActive}
          onClick={onToggleStory}
          className={`flex items-center gap-1.5 rounded-xl border px-3.5 py-2 text-xs font-extrabold tracking-wide transition active:scale-95 ${
            storyActive
              ? 'border-violet-300/70 bg-gradient-to-r from-violet-500/45 to-fuchsia-500/40 text-white shadow-[0_0_18px_-4px_rgba(167,139,250,0.8)]'
              : 'border-violet-400/45 bg-gradient-to-r from-violet-500/20 to-fuchsia-500/15 text-violet-100 hover:from-violet-500/30 hover:to-fuchsia-500/25'
          }`}
        >
          <Clapperboard className="h-3.5 w-3.5" />
          <span>{storyActive ? 'Stop Evolution Story' : 'Evolution Story'}</span>
          <span className="hidden font-semibold text-violet-200/80 sm:inline">Fall → Learn → Sprint</span>
        </button>

        <button
          type="button"
          data-testid="btn-algo-arena"
          aria-pressed={arenaActive}
          onClick={onToggleArena}
          className={`flex items-center gap-1.5 rounded-xl border px-3.5 py-2 text-xs font-extrabold tracking-wide transition active:scale-95 ${
            arenaActive
              ? 'border-sky-300/70 bg-gradient-to-r from-cyan-500/40 via-emerald-500/35 to-amber-500/35 text-white shadow-[0_0_18px_-4px_rgba(56,189,248,0.8)]'
              : 'border-sky-400/45 bg-gradient-to-r from-cyan-500/15 via-emerald-500/10 to-amber-500/15 text-sky-100 hover:from-cyan-500/25 hover:to-amber-500/25'
          }`}
        >
          <Flag className="h-3.5 w-3.5" />
          <span>{arenaActive ? 'Exit 3-Algo Race' : '3-Algo Race'}</span>
          <span className="hidden font-semibold text-sky-200/80 sm:inline">ARS · CMA · OpenAI ES</span>
        </button>
      </div>

      {/* Primary Action Bar */}
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          data-testid="btn-load-preset"
          onClick={onLoadPreset}
          className="flex items-center gap-1.5 rounded-xl border border-emerald-400/40 bg-emerald-500/15 px-3 py-2 text-xs font-bold text-emerald-200 transition hover:bg-emerald-500/25 active:scale-95"
        >
          <Sparkles className="h-3.5 w-3.5 text-emerald-300" />
          <span>Trained Champion</span>
        </button>

        <button
          type="button"
          data-testid="btn-toggle-baseline"
          aria-pressed={useBaseline}
          onClick={onToggleBaseline}
          className={`flex items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-bold transition active:scale-95 ${
            useBaseline
              ? 'border-amber-400/60 bg-amber-500/25 text-amber-100'
              : 'border-white/15 bg-white/5 text-slate-200 hover:border-amber-400/40 hover:bg-amber-500/15'
          }`}
        >
          <GitCompare className="h-3.5 w-3.5 text-amber-300" />
          <span>{useBaseline ? 'Showing Gen 1 · Back to Champion' : 'Gen 1 vs Champion'}</span>
        </button>

        <button
          type="button"
          data-testid="btn-train-live"
          aria-pressed={isTraining}
          onClick={onToggleTrainLive}
          disabled={isBursting}
          className={`flex items-center gap-1.5 rounded-xl border px-3.5 py-2 text-xs font-bold transition active:scale-95 disabled:opacity-50 ${
            isTraining
              ? 'border-fuchsia-400/60 bg-fuchsia-500/25 text-fuchsia-100'
              : 'border-cyan-400/45 bg-cyan-500/20 text-cyan-100 hover:bg-cyan-500/30'
          }`}
        >
          {isTraining ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
          <span>{isTraining ? 'Pause' : 'Train Live'}</span>
        </button>

        <button
          type="button"
          data-testid="btn-turbo-burst"
          onClick={onTurboBurst}
          disabled={isBursting || workerBusy}
          className="flex items-center gap-1.5 rounded-xl border border-violet-400/45 bg-violet-500/20 px-3 py-2 text-xs font-bold text-violet-100 transition hover:bg-violet-500/30 active:scale-95 disabled:opacity-50"
        >
          <FastForward className="h-3.5 w-3.5 text-violet-300" />
          <span>
            {isBursting && burstProgress ? `Burst ${burstProgress.completed}/${burstProgress.total}` : '+5 Iters'}
          </span>
        </button>

        <button
          type="button"
          data-testid="btn-reset-episode"
          onClick={onResetEpisode}
          className="flex items-center gap-1.5 rounded-xl border border-white/15 bg-white/5 px-3 py-2 text-xs font-semibold text-slate-200 transition hover:bg-white/10 active:scale-95"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          <span>Reset Pose</span>
        </button>

        <button
          type="button"
          data-testid="btn-reset-training"
          onClick={onResetTraining}
          className="flex items-center gap-1.5 rounded-xl border border-rose-500/35 bg-rose-500/10 px-3 py-2 text-xs font-semibold text-rose-200 transition hover:bg-rose-500/20 active:scale-95"
        >
          <Trash2 className="h-3.5 w-3.5" />
          <span>Reset RL</span>
        </button>
      </div>

      {/* Simulation & Policy Search Controls */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {/* Algorithm */}
        <label className="flex flex-col gap-1">
          <span className="text-[10px] font-bold tracking-wider text-slate-400 uppercase">RL Algorithm</span>
          <select
            data-testid="select-algorithm"
            value={config.algorithm}
            onChange={(e) => onConfigPatch({ algorithm: e.target.value as Algorithm3DId })}
            className="rounded-xl border border-white/15 bg-[#070c18] px-2.5 py-2 text-xs font-semibold text-slate-100 focus:border-cyan-400 focus:outline-none"
          >
            <option value="ars">ARS V2-t</option>
            <option value="sep-cma-es">Sep-CMA-ES</option>
            <option value="openai-es">OpenAI ES</option>
          </select>
        </label>

        {/* Terrain */}
        <label className="flex flex-col gap-1">
          <span className="text-[10px] font-bold tracking-wider text-slate-400 uppercase">3D Terrain</span>
          <select
            data-testid="select-terrain"
            value={config.terrain}
            onChange={(e) => onConfigPatch({ terrain: e.target.value as Terrain3DId })}
            className="rounded-xl border border-white/15 bg-[#070c18] px-2.5 py-2 text-xs font-semibold text-slate-100 focus:border-cyan-400 focus:outline-none"
          >
            <option value="flat">Flat Lab</option>
            <option value="bumps">3D Bumps</option>
            <option value="blocks">Stepping Blocks</option>
            <option value="ramps">Ramps (Up / Down)</option>
            <option value="slalom">Neon Slalom</option>
          </select>
        </label>

        {/* Gravity */}
        <label className="flex flex-col gap-1">
          <div className="flex items-center justify-between text-[10px] font-bold tracking-wider text-slate-400 uppercase">
            <span>Gravity</span>
            <span className="font-mono text-cyan-300 normal-case">
              {gravityDraft.toFixed(2)} m/s²
              {gravityDraft <= 2.2 ? ' (Moon)' : gravityDraft <= 4.2 ? ' (Mars)' : gravityDraft >= 18 ? ' (2x)' : ''}
            </span>
          </div>
          <input
            type="range"
            data-testid="slider-gravity"
            min={1.62}
            max={20.0}
            step={0.05}
            value={gravityDraft}
            onChange={(e) => setGravityDraft(parseFloat(e.target.value))}
            onPointerUp={(e) => commitGravity(parseFloat(e.currentTarget.value))}
            onKeyUp={(e) => commitGravity(parseFloat(e.currentTarget.value))}
            onBlur={(e) => commitGravity(parseFloat(e.currentTarget.value))}
            className="studio-range mt-1.5 w-full"
          />
        </label>

        {/* Exploration Noise σ & Learning Rate η */}
        <div className="grid grid-cols-2 gap-2">
          <label className="flex flex-col gap-1">
            <div className="flex items-center justify-between text-[10px] font-bold tracking-wider text-slate-400 uppercase">
              <span>
                Noise <span className="normal-case">σ</span>
              </span>
              <span className="font-mono text-cyan-300 normal-case">{config.sigma.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.02}
              max={0.4}
              step={0.01}
              value={config.sigma}
              onChange={(e) => onConfigPatch({ sigma: parseFloat(e.target.value) })}
              className="studio-range mt-1.5 w-full"
            />
          </label>

          <label className="flex flex-col gap-1">
            <div className="flex items-center justify-between text-[10px] font-bold tracking-wider text-slate-400 uppercase">
              <span>
                Step <span className="normal-case">η</span>
              </span>
              <span className="font-mono text-cyan-300 normal-case">{config.learningRate.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.01}
              max={0.25}
              step={0.01}
              value={config.learningRate}
              onChange={(e) => onConfigPatch({ learningRate: parseFloat(e.target.value) })}
              className="studio-range mt-1.5 w-full"
            />
          </label>
        </div>
      </div>

      {/* Quick Gravity Presets & Playback Speed */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Gravity presets">
          <span className="flex items-center gap-1 text-[10px] font-bold tracking-wider text-slate-400 uppercase">
            <Globe2 className="h-3 w-3" /> Gravity
          </span>
          {GRAVITY_PRESETS_3D.map((preset) => {
            const active = Math.abs(config.gravity - preset.gravity) < 0.02;
            return (
              <button
                key={preset.id}
                type="button"
                data-testid={`gravity-preset-${preset.id}`}
                aria-pressed={active}
                onClick={() => {
                  setGravityDraft(preset.gravity);
                  commitGravity(preset.gravity);
                }}
                className={`rounded-full border px-2.5 py-1 text-[11px] font-semibold transition active:scale-95 ${
                  active
                    ? 'border-cyan-400/60 bg-cyan-500/20 text-cyan-100'
                    : 'border-white/10 bg-white/5 text-slate-300 hover:bg-white/10 hover:text-white'
                }`}
              >
                {preset.label}
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Playback speed">
          <span className="flex items-center gap-1 text-[10px] font-bold tracking-wider text-slate-400 uppercase">
            <Gauge className="h-3 w-3" /> Speed
          </span>
          {PLAYBACK_SPEEDS_3D.map((speed) => {
            const active = Math.abs(playbackSpeed - speed.value) < 1e-6;
            return (
              <button
                key={speed.value}
                type="button"
                data-testid={`speed-${speed.value}`}
                aria-pressed={active}
                onClick={() => onPlaybackSpeedChange(speed.value)}
                className={`rounded-full border px-2.5 py-1 text-[11px] font-semibold transition active:scale-95 ${
                  active
                    ? 'border-violet-400/60 bg-violet-500/20 text-violet-100'
                    : 'border-white/10 bg-white/5 text-slate-300 hover:bg-white/10 hover:text-white'
                }`}
              >
                {speed.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Policy Export / Import */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 pt-2.5">
        <span className="text-[11px] text-slate-400">
          WebWorker RL · Pop {config.populationSize} · MLP {config.hiddenLayers.join('×')}
        </span>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            data-testid="btn-export-policy"
            onClick={onExportPolicy}
            className="flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-2.5 py-1.5 text-[11px] font-semibold text-slate-200 transition hover:border-cyan-400/40 hover:bg-white/10"
          >
            <Download className="h-3.5 w-3.5 text-cyan-300" />
            <span>Export JSON</span>
          </button>

          <button
            type="button"
            data-testid="btn-import-policy"
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-2.5 py-1.5 text-[11px] font-semibold text-slate-200 transition hover:border-cyan-400/40 hover:bg-white/10"
          >
            <Upload className="h-3.5 w-3.5 text-sky-300" />
            <span>Import JSON</span>
          </button>

          <input
            ref={fileInputRef}
            type="file"
            accept=".json,application/json"
            onChange={handleFileChange}
            className="hidden"
          />
        </div>
      </div>
    </div>
  );
}
