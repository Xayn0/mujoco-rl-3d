import { useMemo } from 'react';
import type { IterationStats3D, PolicyGenome3D } from '../types/rl3d';
import { Award, TrendingUp } from 'lucide-react';

export interface TelemetryChartProps {
  history: IterationStats3D[];
  milestones: Array<{ iteration: number; genome: PolicyGenome3D }>;
  champion: PolicyGenome3D | null;
  activeGenomeId: string | null;
  onSelectMilestone: (genome: PolicyGenome3D, label: string) => void;
}

const W = 560;
const H = 190;
const PAD_L = 44;
const PAD_R = 42;
const PAD_T = 16;
const PAD_B = 26;
const PLOT_W = W - PAD_L - PAD_R;
const PLOT_H = H - PAD_T - PAD_B;

function buildPath(pts: Array<[number, number]>): string {
  if (pts.length === 0) return '';
  let d = `M ${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`;
  for (let i = 1; i < pts.length; i++) {
    d += ` L ${pts[i][0].toFixed(1)} ${pts[i][1].toFixed(1)}`;
  }
  return d;
}

export function TelemetryChart({
  history,
  milestones,
  champion,
  activeGenomeId,
  onSelectMilestone,
}: TelemetryChartProps) {
  const chartData = useMemo(() => {
    if (history.length === 0) return null;

    const minIter = history[0].iteration;
    const maxIter = Math.max(minIter + 1, history[history.length - 1].iteration);

    let minRet = Infinity;
    let maxRet = -Infinity;
    let maxDist = 1;

    for (const h of history) {
      if (Number.isFinite(h.bestReturn)) {
        if (h.bestReturn < minRet) minRet = h.bestReturn;
        if (h.bestReturn > maxRet) maxRet = h.bestReturn;
      }
      if (Number.isFinite(h.meanReturn)) {
        if (h.meanReturn < minRet) minRet = h.meanReturn;
        if (h.meanReturn > maxRet) maxRet = h.meanReturn;
      }
      if (Number.isFinite(h.bestDistance) && h.bestDistance > maxDist) {
        maxDist = h.bestDistance;
      }
    }

    if (!Number.isFinite(minRet) || !Number.isFinite(maxRet)) {
      minRet = 0;
      maxRet = 100;
    }
    const retSpan = Math.max(10, maxRet - minRet);
    const retLo = minRet - retSpan * 0.08;
    const retHi = maxRet + retSpan * 0.08;
    const distHi = maxDist * 1.1;

    const xOf = (iter: number) => PAD_L + ((iter - minIter) / (maxIter - minIter)) * PLOT_W;
    const yRet = (val: number) => PAD_T + PLOT_H - ((val - retLo) / (retHi - retLo)) * PLOT_H;
    const yDist = (val: number) => PAD_T + PLOT_H - (Math.max(0, val) / distHi) * PLOT_H;

    const bestPts: Array<[number, number]> = [];
    const meanPts: Array<[number, number]> = [];
    const distPts: Array<[number, number]> = [];

    for (const h of history) {
      const x = xOf(h.iteration);
      bestPts.push([x, yRet(h.bestReturn)]);
      meanPts.push([x, yRet(h.meanReturn)]);
      distPts.push([x, yDist(h.bestDistance)]);
    }

    const bestPath = buildPath(bestPts);
    const areaPath =
      bestPts.length >= 2
        ? `${bestPath} L ${bestPts[bestPts.length - 1][0].toFixed(1)} ${(PAD_T + PLOT_H).toFixed(1)} L ${bestPts[0][0].toFixed(1)} ${(PAD_T + PLOT_H).toFixed(1)} Z`
        : '';

    const latest = history[history.length - 1];
    return {
      minIter,
      maxIter,
      retLo,
      retHi,
      distHi,
      bestPath,
      areaPath,
      meanPath: buildPath(meanPts),
      distPath: buildPath(distPts),
      latest,
    };
  }, [history]);

  const chips = useMemo(() => {
    const items: Array<{ key: string; label: string; genome: PolicyGenome3D; isChampion: boolean }> = [];
    for (const m of milestones) {
      const isChamp = champion !== null && m.genome.id === champion.id;
      items.push({
        key: `ms-${m.iteration}-${m.genome.id}`,
        label: isChamp ? `Champion (#${m.iteration})` : `Iter ${m.iteration}`,
        genome: m.genome,
        isChampion: isChamp,
      });
    }
    if (champion && !items.some((it) => it.genome.id === champion.id)) {
      items.push({
        key: `champ-${champion.id}`,
        label: `Champion (#${champion.iteration})`,
        genome: champion,
        isChampion: true,
      });
    }
    return items;
  }, [milestones, champion]);

  return (
    <div data-testid="telemetry-chart" className="studio-panel rounded-2xl p-3">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <TrendingUp className="h-4 w-4 text-emerald-400" />
          <div>
            <h2 className="text-xs font-bold tracking-wider text-slate-200 uppercase">RL Learning Curve</h2>
            <p className="text-[11px] text-slate-400">
              {chartData
                ? `${history.length} iters · Peak ${chartData.latest.champion.distance.toFixed(2)} m · Return ${chartData.latest.champion.returnScore.toFixed(0)}`
                : 'Press Train Live or +5 Iters to record policy search progress'}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-[10px] font-semibold">
          <span className="flex items-center gap-1 text-emerald-300">
            <span className="h-2 w-2 rounded-full bg-emerald-400" />
            Best Return
          </span>
          <span className="flex items-center gap-1 text-violet-300">
            <span className="h-0.5 w-3 bg-violet-400" />
            Mean Return
          </span>
          <span className="flex items-center gap-1 text-cyan-300">
            <span className="h-2 w-2 rounded-full bg-cyan-400" />
            Best Distance (m)
          </span>
        </div>
      </div>

      {/* Responsive Dual-Metric SVG */}
      <div className="w-full overflow-hidden rounded-xl border border-white/10 bg-[#070c18]">
        <svg viewBox={`0 0 ${W} ${H}`} className="block h-[185px] w-full" role="img" aria-label="RL Learning Curve">
          <defs>
            <linearGradient id="rlBestArea" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#10b981" stopOpacity="0.28" />
              <stop offset="100%" stopColor="#10b981" stopOpacity="0.01" />
            </linearGradient>
          </defs>

          {/* Horizontal Grid Lines */}
          {[0, 0.25, 0.5, 0.75, 1].map((t) => {
            const y = PAD_T + t * PLOT_H;
            return (
              <line
                key={t}
                x1={PAD_L}
                x2={W - PAD_R}
                y1={y}
                y2={y}
                stroke="rgba(148, 163, 184, 0.12)"
                strokeWidth="1"
              />
            );
          })}

          {chartData ? (
            <>
              {/* Left Y-axis ticks (Return) */}
              {[0, 0.5, 1].map((t) => {
                const y = PAD_T + (1 - t) * PLOT_H;
                const val = chartData.retLo + t * (chartData.retHi - chartData.retLo);
                return (
                  <text
                    key={`ret-${t}`}
                    x={PAD_L - 6}
                    y={y + 3}
                    textAnchor="end"
                    fontSize="9.5"
                    fill="#94a3b8"
                    fontFamily="ui-monospace, monospace"
                  >
                    {val.toFixed(0)}
                  </text>
                );
              })}

              {/* Right Y-axis ticks (Distance m) */}
              {[0, 0.5, 1].map((t) => {
                const y = PAD_T + (1 - t) * PLOT_H;
                const val = t * chartData.distHi;
                return (
                  <text
                    key={`dist-${t}`}
                    x={W - PAD_R + 6}
                    y={y + 3}
                    textAnchor="start"
                    fontSize="9.5"
                    fill="#38bdf8"
                    fontFamily="ui-monospace, monospace"
                  >
                    {val.toFixed(1)}m
                  </text>
                );
              })}

              {/* X-axis iteration ticks */}
              <text
                x={PAD_L}
                y={H - 7}
                textAnchor="start"
                fontSize="9.5"
                fill="#64748b"
                fontFamily="ui-monospace, monospace"
              >
                Iter {chartData.minIter}
              </text>
              <text
                x={W - PAD_R}
                y={H - 7}
                textAnchor="end"
                fontSize="9.5"
                fill="#64748b"
                fontFamily="ui-monospace, monospace"
              >
                Iter {chartData.maxIter}
              </text>

              {/* Curves */}
              {chartData.areaPath && <path d={chartData.areaPath} fill="url(#rlBestArea)" />}
              <path
                d={chartData.meanPath}
                fill="none"
                stroke="#a78bfa"
                strokeWidth="1.5"
                strokeDasharray="4 3"
                opacity="0.85"
              />
              <path d={chartData.distPath} fill="none" stroke="#22d3ee" strokeWidth="1.8" opacity="0.92" />
              <path d={chartData.bestPath} fill="none" stroke="#10b981" strokeWidth="2.2" />
            </>
          ) : (
            <text x={W / 2} y={H / 2} textAnchor="middle" fontSize="12" fill="#64748b">
              No training iterations recorded yet
            </text>
          )}
        </svg>
      </div>

      {/* Clickable Milestone Replay Chips */}
      {chips.length > 0 && (
        <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
          <span className="flex items-center gap-1 text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
            <Award className="h-3 w-3 text-amber-400" />
            Milestones:
          </span>
          {chips.map((chip) => {
            const active = activeGenomeId === chip.genome.id;
            return (
              <button
                key={chip.key}
                type="button"
                onClick={() => onSelectMilestone(chip.genome, chip.label)}
                className={`rounded-lg border px-2 py-1 text-[11px] font-semibold transition ${
                  active
                    ? chip.isChampion
                      ? 'border-emerald-400/60 bg-emerald-500/20 text-emerald-200'
                      : 'border-cyan-400/60 bg-cyan-500/20 text-cyan-200'
                    : 'border-white/10 bg-white/5 text-slate-300 hover:border-cyan-400/40 hover:bg-white/10 hover:text-white'
                }`}
              >
                <span>{chip.label}</span>
                <span className="ml-1 font-mono text-[10px] opacity-75">{chip.genome.distance.toFixed(1)}m</span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
