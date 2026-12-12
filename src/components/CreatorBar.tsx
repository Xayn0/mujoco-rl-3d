import { useEffect, useRef, useState, type RefObject } from 'react';
import { Capacitor } from '@capacitor/core';
import type { CreatorAspect3D, CreatorConfig3D, RobotId3D } from '../types/rl3d';
import { Brain, Camera, Circle, Compass, Film, Footprints, Square, Waves } from 'lucide-react';

export interface CreatorBarProps {
  robot: RobotId3D;
  config: CreatorConfig3D;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  /**
   * Renders the WebGL frame synchronously and reads it back (needed because the renderer runs with
   * preserveDrawingBuffer: false). Falls back to a plain canvas.toBlob when absent.
   */
  captureFramePng?: () => Promise<Blob | null>;
  onChange: (patch: Partial<CreatorConfig3D>) => void;
  onStatusToast: (msg: string) => void;
}

const ASPECT_OPTIONS: Array<{ id: CreatorAspect3D; label: string }> = [
  { id: 'studio', label: 'Studio' },
  { id: 'reels-9-16', label: '9:16 Reels' },
  { id: 'youtube-16-9', label: '16:9 YouTube' },
  { id: 'square-1-1', label: '1:1 Square' },
];

function triggerWebBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 4000);
}

export async function deliverExportBlob(
  blob: Blob,
  filename: string,
  mimeType: string,
  onStatusToast: (msg: string) => void,
): Promise<void> {
  if (Capacitor.isNativePlatform()) {
    try {
      const file = new File([blob], filename, { type: mimeType });
      if (
        typeof navigator !== 'undefined' &&
        typeof navigator.share === 'function' &&
        typeof navigator.canShare === 'function' &&
        navigator.canShare({ files: [file] })
      ) {
        await navigator.share({ files: [file], title: filename });
        onStatusToast(`Shared ${filename}`);
        return;
      }
    } catch {
      // Fall through to honest unavailable notice below.
    }
    onStatusToast('Native file export unavailable on this device (Web Share API for files not supported).');
    return;
  }

  triggerWebBlobDownload(blob, filename);
  onStatusToast(`Saved ${filename}`);
}

export function CreatorBar({ robot, config, canvasRef, captureFramePng, onChange, onStatusToast }: CreatorBarProps) {
  const [isRecording, setIsRecording] = useState(false);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const abortRecordingRef = useRef<(() => void) | null>(null);

  // Clean up any active recording on unmount
  useEffect(() => {
    return () => {
      abortRecordingRef.current?.();
      abortRecordingRef.current = null;
      recorderRef.current = null;
    };
  }, []);

  const handleSaveThumbnail = () => {
    const canvas = canvasRef.current;
    if (!canvas) {
      onStatusToast('3D viewport canvas unavailable.');
      return;
    }

    const filename = `mujoco-rl3d-${robot}-${Date.now()}.png`;
    const deliver = (blob: Blob | null) => {
      if (!blob) {
        onStatusToast('Thumbnail capture failed (WebGL buffer unavailable).');
        return;
      }
      void deliverExportBlob(blob, filename, 'image/png', onStatusToast);
    };

    if (captureFramePng) {
      void captureFramePng().then(deliver, () => deliver(null));
    } else if (typeof canvas.toBlob === 'function') {
      canvas.toBlob(deliver, 'image/png');
    } else {
      onStatusToast('Thumbnail export unsupported in this browser.');
    }
  };

  const handleToggleRecord = () => {
    // Stop active recording
    if (recorderRef.current) {
      const active = recorderRef.current;
      try {
        if (active.state !== 'inactive') {
          active.stop();
        }
      } catch {
        // Ignore stop errors
      }
      setIsRecording(false);
      return;
    }

    const canvas = canvasRef.current;
    if (!canvas || typeof canvas.captureStream !== 'function' || typeof MediaRecorder === 'undefined') {
      onStatusToast('60fps video recording is unavailable in this browser.');
      return;
    }

    const candidates = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'];
    const mimeType = candidates.find((m) => MediaRecorder.isTypeSupported(m)) ?? '';

    let stream: MediaStream;
    let recorder: MediaRecorder;
    try {
      stream = canvas.captureStream(60);
      recorder = mimeType
        ? new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 6_000_000 })
        : new MediaRecorder(stream);
    } catch {
      onStatusToast('Could not start 60fps canvas capture.');
      return;
    }

    // Per-recording closure variables (audit-hardened)
    const chunks: BlobPart[] = [];
    let aborted = false;

    const cleanupStream = () => {
      for (const track of stream.getTracks()) {
        try {
          track.stop();
        } catch {
          // Ignore
        }
      }
    };

    abortRecordingRef.current = () => {
      aborted = true;
      if (recorderRef.current === recorder) {
        recorderRef.current = null;
      }
      try {
        if (recorder.state !== 'inactive') recorder.stop();
      } catch {
        // Ignore
      }
      cleanupStream();
    };

    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        chunks.push(ev.data);
      }
    };

    recorder.onerror = () => {
      cleanupStream();
      if (recorderRef.current === recorder) {
        recorderRef.current = null;
        abortRecordingRef.current = null;
        setIsRecording(false);
      }
      if (!aborted) {
        onStatusToast('Recording stopped due to a media encoder error.');
      }
    };

    recorder.onstop = () => {
      cleanupStream();
      if (recorderRef.current === recorder) {
        recorderRef.current = null;
        abortRecordingRef.current = null;
        setIsRecording(false);
      }
      if (aborted || chunks.length === 0) return;

      const outType = mimeType || 'video/webm';
      const blob = new Blob(chunks, { type: outType });
      const filename = `mujoco-rl3d-${robot}-${Date.now()}.webm`;
      void deliverExportBlob(blob, filename, outType, onStatusToast);
    };

    recorderRef.current = recorder;
    setIsRecording(true);
    recorder.start(250);
    onStatusToast('Recording 60fps 3D showcase…');
  };

  return (
    <div className="studio-panel rounded-2xl p-3">
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        {/* Aspect Ratio Framing */}
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-[10px] font-bold tracking-wider text-slate-400 uppercase">Creator Studio</span>
          {ASPECT_OPTIONS.map((opt) => {
            const active = config.aspect === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                data-testid={`aspect-${opt.id}`}
                aria-pressed={active}
                onClick={() => onChange({ aspect: opt.id })}
                className={`rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition ${
                  active
                    ? 'border-cyan-400/55 bg-cyan-500/20 text-cyan-200'
                    : 'border-white/10 bg-white/5 text-slate-300 hover:bg-white/10 hover:text-white'
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>

        {/* PhD 3D Overlay Toggles */}
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            data-testid="toggle-forces"
            aria-pressed={config.showForces}
            onClick={() => onChange({ showForces: !config.showForces })}
            className={`flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition ${
              config.showForces
                ? 'border-emerald-400/50 bg-emerald-500/15 text-emerald-200'
                : 'border-white/10 bg-white/5 text-slate-400 hover:text-slate-200'
            }`}
          >
            <Footprints className="h-3 w-3" />
            <span>GRF</span>
          </button>

          <button
            type="button"
            data-testid="toggle-com"
            aria-pressed={config.showComProjection}
            onClick={() => onChange({ showComProjection: !config.showComProjection })}
            className={`flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition ${
              config.showComProjection
                ? 'border-sky-400/50 bg-sky-500/15 text-sky-200'
                : 'border-white/10 bg-white/5 text-slate-400 hover:text-slate-200'
            }`}
          >
            <Compass className="h-3 w-3" />
            <span>CoM &amp; Hull</span>
          </button>

          <button
            type="button"
            data-testid="toggle-trails"
            aria-pressed={config.showTrails}
            onClick={() => onChange({ showTrails: !config.showTrails })}
            className={`flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition ${
              config.showTrails
                ? 'border-cyan-400/50 bg-cyan-500/15 text-cyan-200'
                : 'border-white/10 bg-white/5 text-slate-400 hover:text-slate-200'
            }`}
          >
            <Waves className="h-3 w-3" />
            <span>Trails</span>
          </button>

          <button
            type="button"
            data-testid="toggle-brain"
            aria-pressed={config.showBrainHud}
            onClick={() => onChange({ showBrainHud: !config.showBrainHud })}
            className={`flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition ${
              config.showBrainHud
                ? 'border-violet-400/50 bg-violet-500/15 text-violet-200'
                : 'border-white/10 bg-white/5 text-slate-400 hover:text-slate-200'
            }`}
          >
            <Brain className="h-3 w-3" />
            <span>Brain HUD</span>
          </button>
        </div>

        {/* Capture Controls */}
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            data-testid="btn-save-thumbnail"
            onClick={handleSaveThumbnail}
            className="flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-2.5 py-1.5 text-[11px] font-semibold text-slate-200 transition hover:border-cyan-400/40 hover:bg-white/10 active:scale-95"
          >
            <Camera className="h-3.5 w-3.5 text-cyan-300" />
            <span>Thumbnail PNG</span>
          </button>

          <button
            type="button"
            data-testid="btn-record-video"
            aria-pressed={isRecording}
            onClick={handleToggleRecord}
            className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[11px] font-bold transition active:scale-95 ${
              isRecording
                ? 'border-rose-400/65 bg-rose-500/25 text-rose-100'
                : 'border-cyan-400/40 bg-cyan-500/15 text-cyan-100 hover:bg-cyan-500/25'
            }`}
          >
            {isRecording ? (
              <>
                <Square className="h-3 w-3 fill-current text-rose-300" />
                <span>Stop</span>
              </>
            ) : (
              <>
                <Film className="h-3.5 w-3.5 text-cyan-300" />
                <Circle className="h-2 w-2 fill-rose-400 text-rose-400" />
                <span>Record 60fps</span>
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
}
