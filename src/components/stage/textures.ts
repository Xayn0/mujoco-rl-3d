import * as THREE from 'three';
import type { EvolutionStoryStage } from '../../rl/evolutionStory';

/**
 * Procedural canvas textures for the 3D stage (floor grid, distance labels, contact shadow, lane name
 * tags) and the Evolution Story chapter banner that is rendered inside the WebGL frame.
 * Every factory returns null when a 2D canvas context is unavailable (e.g. jsdom).
 */

export function createBlueprintFloorTexture(): THREE.CanvasTexture | null {
  try {
    const size = 512;
    const texCanvas = document.createElement('canvas');
    texCanvas.width = size;
    texCanvas.height = size;
    const ctx = texCanvas.getContext('2d');
    if (!ctx) return null;

    ctx.fillStyle = '#090e1c';
    ctx.fillRect(0, 0, size, size);

    // Subtle radial tile vignette for obsidian depth
    const grad = ctx.createRadialGradient(size / 2, size / 2, 24, size / 2, size / 2, size * 0.72);
    grad.addColorStop(0, 'rgba(30, 58, 138, 0.14)');
    grad.addColorStop(1, 'rgba(6, 9, 19, 0.18)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);

    // Minor 0.25m subgrid
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.11)';
    ctx.lineWidth = 1;
    const subStep = size / 4;
    for (let i = 1; i < 4; i++) {
      const p = i * subStep + 0.5;
      ctx.beginPath();
      ctx.moveTo(p, 0);
      ctx.lineTo(p, size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, p);
      ctx.lineTo(size, p);
      ctx.stroke();
    }

    // Major 1m blueprint grid border
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.34)';
    ctx.lineWidth = 2;
    ctx.strokeRect(1, 1, size - 2, size - 2);

    // Corner intersection crosshair ticks
    ctx.fillStyle = 'rgba(103, 232, 249, 0.7)';
    ctx.fillRect(0, 0, 10, 2);
    ctx.fillRect(0, 0, 2, 10);

    const texture = new THREE.CanvasTexture(texCanvas);
    texture.wrapS = THREE.RepeatWrapping;
    texture.wrapT = THREE.RepeatWrapping;
    texture.repeat.set(160, 160);
    texture.anisotropy = 8;
    texture.colorSpace = THREE.SRGBColorSpace;
    return texture;
  } catch {
    return null;
  }
}

export function createDistanceLabelTexture(meters: number): THREE.CanvasTexture | null {
  try {
    const c = document.createElement('canvas');
    c.width = 256;
    c.height = 96;
    const ctx = c.getContext('2d');
    if (!ctx) return null;
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.fillStyle = 'rgba(6, 182, 212, 0.14)';
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.65)';
    ctx.lineWidth = 3;
    ctx.fillRect(8, 12, c.width - 16, c.height - 24);
    ctx.strokeRect(8, 12, c.width - 16, c.height - 24);
    ctx.fillStyle = '#67e8f9';
    ctx.font = '700 44px Inter, ui-sans-serif, system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(`${meters}m`, c.width / 2, c.height / 2 + 2);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  } catch {
    return null;
  }
}

/** Soft radial contact-shadow disc texture (dark centre fading to transparent). */
export function createContactShadowTexture(): THREE.CanvasTexture | null {
  try {
    const size = 128;
    const c = document.createElement('canvas');
    c.width = size;
    c.height = size;
    const ctx = c.getContext('2d');
    if (!ctx) return null;
    const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
    g.addColorStop(0, 'rgba(0, 0, 0, 0.78)');
    g.addColorStop(0.45, 'rgba(0, 0, 0, 0.42)');
    g.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, size, size);
    return new THREE.CanvasTexture(c);
  } catch {
    return null;
  }
}

/** Floating lane name tag (used above each Arena robot). */
export function createNameTagTexture(text: string, color: string): THREE.CanvasTexture | null {
  try {
    const c = document.createElement('canvas');
    c.width = 384;
    c.height = 96;
    const ctx = c.getContext('2d');
    if (!ctx) return null;
    ctx.fillStyle = 'rgba(6, 9, 19, 0.78)';
    roundRectPath(ctx, 6, 10, c.width - 12, c.height - 20, 22);
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = 4;
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.font = '800 44px Inter, ui-sans-serif, system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, c.width / 2, c.height / 2 + 2);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  } catch {
    return null;
  }
}

function roundRectPath(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
  const rr = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.lineTo(x + w - rr, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
  ctx.lineTo(x + w, y + h - rr);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
  ctx.lineTo(x + rr, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
  ctx.lineTo(x, y + rr);
  ctx.quadraticCurveTo(x, y, x + rr, y);
  ctx.closePath();
}

export const STORY_BANNER_WIDTH = 1024;
export const STORY_BANNER_HEIGHT = 208;

const STAGE_ACCENTS: Record<EvolutionStoryStage['key'], string> = {
  untrained: '#f59e0b',
  early: '#38bdf8',
  balance: '#a78bfa',
  champion: '#10b981',
};

/** Accent colour for a story chapter (banner edge + progress strip). */
export function storyAccent(key: EvolutionStoryStage['key']): string {
  return STAGE_ACCENTS[key];
}

/**
 * Draws the chapter banner ("GEN 1 · 0.37m" + chapter title) into a 1024x208 canvas
 * that is uploaded as a texture and rendered inside the WebGL frame, so it is burned into PNG/video.
 */
export function drawStoryBanner(
  ctx: CanvasRenderingContext2D,
  stage: EvolutionStoryStage,
  index: number,
  total: number,
  robotName: string,
): void {
  const W = STORY_BANNER_WIDTH;
  const H = STORY_BANNER_HEIGHT;
  const accent = storyAccent(stage.key);
  ctx.clearRect(0, 0, W, H);

  ctx.fillStyle = 'rgba(4, 7, 16, 0.84)';
  roundRectPath(ctx, 6, 6, W - 12, H - 12, 34);
  ctx.fill();
  ctx.lineWidth = 5;
  ctx.strokeStyle = accent;
  ctx.stroke();

  // Accent spine on the left edge.
  ctx.fillStyle = accent;
  roundRectPath(ctx, 30, 34, 12, H - 68, 6);
  ctx.fill();

  ctx.textBaseline = 'alphabetic';
  ctx.textAlign = 'left';
  ctx.fillStyle = 'rgba(203, 213, 225, 0.92)';
  ctx.font = '700 30px Inter, ui-sans-serif, system-ui, sans-serif';
  ctx.fillText(`EVOLUTION STORY · CHAPTER ${index + 1}/${total} · ${robotName.toUpperCase()}`, 66, 62);

  ctx.fillStyle = '#ffffff';
  ctx.font = '900 84px Inter, ui-sans-serif, system-ui, sans-serif';
  ctx.fillText(stage.headline, 62, 150);

  ctx.textAlign = 'right';
  ctx.fillStyle = accent;
  ctx.font = '800 46px Inter, ui-sans-serif, system-ui, sans-serif';
  ctx.fillText(stage.title, W - 46, 150);
}
