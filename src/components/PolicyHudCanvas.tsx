import { useEffect, useRef, type RefObject } from 'react';
import { ROBOT_META_3D, type RobotId3D, type SimFrame3D } from '../types/rl3d';

export interface PolicyHudCanvasProps {
  robot: RobotId3D;
  frameRef: RefObject<SimFrame3D | null>;
  layerSizes: number[];
}

function activationColor(v: number, alpha = 1): string {
  const clamped = Math.max(-1, Math.min(1, v));
  if (clamped >= 0) {
    const g = Math.round(165 + clamped * 70);
    return `rgba(34, ${g}, 238, ${alpha})`;
  }
  const r = Math.round(190 + Math.abs(clamped) * 65);
  return `rgba(${r}, 63, 125, ${alpha})`;
}

export function PolicyHudCanvas({ robot, frameRef, layerSizes }: PolicyHudCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const robotRef = useRef<RobotId3D>(robot);
  const layerSizesRef = useRef<number[]>(layerSizes);

  robotRef.current = robot;
  layerSizesRef.current = layerSizes;

  // Single ResizeObserver mounted once ([] deps) + lightweight canvas paint loop
  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;

    let cssW = Math.max(260, container.clientWidth || 360);
    let cssH = Math.max(190, container.clientHeight || 220);

    const syncSize = (w: number, h: number) => {
      cssW = Math.max(240, Math.round(w));
      cssH = Math.max(180, Math.round(h));
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    };

    syncSize(cssW, cssH);

    const resizeObserver =
      typeof ResizeObserver !== 'undefined'
        ? new ResizeObserver((entries) => {
            const entry = entries[0];
            if (!entry) return;
            syncSize(entry.contentRect.width, entry.contentRect.height);
          })
        : null;
    resizeObserver?.observe(container);

    let ctx: CanvasRenderingContext2D | null = null;
    try {
      ctx = canvas.getContext('2d');
    } catch {
      ctx = null;
    }

    let rafId = 0;
    let lastDraw = 0;

    const draw = (ts: number) => {
      rafId = requestAnimationFrame(draw);
      if (!ctx || ts - lastDraw < 33) return; // ~30fps HUD refresh
      lastDraw = ts;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      ctx.save();
      ctx.scale(dpr, dpr);

      // Background
      ctx.fillStyle = '#070c18';
      ctx.fillRect(0, 0, cssW, cssH);

      const frame = frameRef.current;
      const meta = ROBOT_META_3D[robotRef.current];
      const sizes = layerSizesRef.current.length === 4 ? layerSizesRef.current : [meta.obsDim, 16, 12, meta.actDim];

      const rawObs = frame?.observations ?? [];
      const h1 = frame?.nnHidden1 ?? [];
      const h2 = frame?.nnHidden2 ?? [];
      const acts = frame?.nnActions ?? [];

      // Sample down observations visually to max 14 nodes so the graph stays crisp
      const obsSampleCount = Math.min(14, sizes[0]);
      const obsDisplay: number[] = [];
      for (let i = 0; i < obsSampleCount; i++) {
        const srcIdx = Math.floor((i * sizes[0]) / obsSampleCount);
        const val = rawObs[srcIdx] ?? 0;
        obsDisplay.push(Math.tanh(val * 0.45));
      }

      const h1Display: number[] = [];
      const h1Count = Math.min(14, sizes[1]);
      for (let i = 0; i < h1Count; i++) h1Display.push(h1[i] ?? 0);

      const h2Display: number[] = [];
      const h2Count = Math.min(12, sizes[2]);
      for (let i = 0; i < h2Count; i++) h2Display.push(h2[i] ?? 0);

      const actCount = meta.actDim;
      const actDisplay: number[] = [];
      for (let i = 0; i < actCount; i++) actDisplay.push(acts[i] ?? 0);

      const layers = [
        { label: `OBS (${sizes[0]})`, values: obsDisplay },
        { label: `H1 (${sizes[1]})`, values: h1Display },
        { label: `H2 (${sizes[2]})`, values: h2Display },
        { label: `ACT (${sizes[3]})`, values: actDisplay },
      ];

      const padLeft = 24;
      const padRight = 92; // space for joint labels + torque bars
      const padTop = 26;
      const padBottom = 16;
      const usableW = Math.max(120, cssW - padLeft - padRight);
      const usableH = Math.max(100, cssH - padTop - padBottom);

      const colXs = layers.map((_, idx) => padLeft + (usableW * idx) / (layers.length - 1));
      const coords: Array<Array<{ x: number; y: number; v: number }>> = layers.map((layer, lIdx) => {
        const n = Math.max(1, layer.values.length);
        return layer.values.map((v, i) => ({
          x: colXs[lIdx],
          y: padTop + ((i + 0.5) * usableH) / n,
          v,
        }));
      });

      // Draw sparse glowing synapses between adjacent layers
      for (let l = 0; l < coords.length - 1; l++) {
        const from = coords[l];
        const to = coords[l + 1];
        for (let i = 0; i < from.length; i++) {
          const a = from[i];
          const magA = Math.abs(a.v);
          if (magA < 0.08 && i % 2 === 1) continue;
          for (let j = 0; j < to.length; j++) {
            if ((i + j) % 2 !== 0 && l < 2) continue;
            const b = to[j];
            const strength = Math.min(1, (magA + Math.abs(b.v)) * 0.5);
            ctx.strokeStyle = activationColor(b.v, 0.06 + strength * 0.24);
            ctx.lineWidth = 0.6 + strength * 0.9;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
          }
        }
      }

      // Draw layer headers
      ctx.font = '600 10px Inter, ui-sans-serif, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillStyle = '#94a3b8';
      layers.forEach((layer, idx) => {
        ctx.fillText(layer.label, colXs[idx], 14);
      });

      // Draw neurons
      for (let l = 0; l < coords.length; l++) {
        const col = coords[l];
        for (let i = 0; i < col.length; i++) {
          const node = col[i];
          const mag = Math.abs(node.v);
          const radius = l === 3 ? 4.4 : 3.4;

          ctx.beginPath();
          ctx.arc(node.x, node.y, radius + mag * 1.4, 0, Math.PI * 2);
          ctx.fillStyle = activationColor(node.v, 0.22 + mag * 0.78);
          ctx.fill();

          ctx.beginPath();
          ctx.arc(node.x, node.y, radius * 0.65, 0, Math.PI * 2);
          ctx.fillStyle = '#e2e8f0';
          ctx.globalAlpha = 0.35 + mag * 0.65;
          ctx.fill();
          ctx.globalAlpha = 1;
        }
      }

      // Actuator labels + bipolar torque mini-bars on the right
      const actNodes = coords[3];
      const barX = colXs[3] + 10;
      const barW = 28;
      ctx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';

      for (let i = 0; i < actNodes.length; i++) {
        const node = actNodes[i];
        const label = meta.actuatorLabels[i] ?? `J${i}`;

        // Bar track
        ctx.fillStyle = 'rgba(148, 163, 184, 0.14)';
        ctx.fillRect(barX, node.y - 3, barW, 6);

        // Center zero line
        const midX = barX + barW / 2;
        const fillW = (Math.max(-1, Math.min(1, node.v)) * barW) / 2;
        ctx.fillStyle = activationColor(node.v, 0.92);
        if (fillW >= 0) {
          ctx.fillRect(midX, node.y - 3, fillW, 6);
        } else {
          ctx.fillRect(midX + fillW, node.y - 3, -fillW, 6);
        }

        ctx.fillStyle = '#cbd5e1';
        ctx.fillText(label, barX + barW + 6, node.y + 0.5);
      }

      ctx.restore();
    };

    rafId = requestAnimationFrame(draw);

    return () => {
      cancelAnimationFrame(rafId);
      resizeObserver?.disconnect();
    };
  }, [frameRef]);

  return (
    <div className="studio-panel rounded-2xl p-3">
      <div className="mb-2 flex items-center justify-between gap-2">
        <div>
          <h2 className="text-xs font-bold tracking-wider text-cyan-300 uppercase">Live Policy MLP Brain</h2>
          <p className="text-[11px] text-slate-400">
            Real-time 4-layer tanh activations ({layerSizes.join(' → ')})
          </p>
        </div>
        <div className="flex items-center gap-2 text-[10px] font-medium text-slate-400">
          <span className="flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-cyan-400" />
            +Torque
          </span>
          <span className="flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-rose-500" />
            −Torque
          </span>
        </div>
      </div>

      <div ref={containerRef} className="h-[220px] w-full overflow-hidden rounded-xl border border-cyan-500/15">
        <canvas ref={canvasRef} data-testid="policy-hud-canvas" className="block h-full w-full" />
      </div>
    </div>
  );
}
