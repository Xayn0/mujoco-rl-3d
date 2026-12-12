import * as THREE from 'three';
import type { GeomVisualSpec } from '../../types/rl3d';
import type { EvolutionStoryStage } from '../../rl/evolutionStory';

/**
 * Pure Three.js / canvas helpers for the MuJoCo 3D stage: procedural textures, PBR geom builders,
 * allocation-free convex hull math, and the burned-in cinematic overlay drawing.
 */

export const MAX_HULL_VERTS = 16;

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

export function buildGeomGeometry(spec: GeomVisualSpec): THREE.BufferGeometry {
  const [sx, sy, sz] = spec.size;
  switch (spec.shape) {
    case 'capsule':
      return new THREE.CapsuleGeometry(Math.max(0.01, sx), Math.max(0.01, sy * 2), 10, 18).rotateX(Math.PI / 2);
    case 'cylinder':
      return new THREE.CylinderGeometry(Math.max(0.01, sx), Math.max(0.01, sx), Math.max(0.01, sy * 2), 18).rotateX(
        Math.PI / 2,
      );
    case 'sphere':
      return new THREE.SphereGeometry(Math.max(0.01, sx), 20, 16);
    case 'box':
    default:
      return new THREE.BoxGeometry(
        Math.max(0.01, sx * 2),
        Math.max(0.01, sy * 2),
        Math.max(0.01, sz * 2),
      );
  }
}

/** Perceived luminance test for MJCF rgba (true for the light shell parts). */
export function isBrightRgba(rgba: readonly number[]): boolean {
  return 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2] > 0.5;
}

export function buildGeomMaterial(spec: GeomVisualSpec): THREE.MeshStandardMaterial {
  if (spec.role === 'sensor') {
    return new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      metalness: 0.25,
      roughness: 0.14,
      emissive: 0x22d3ee,
      emissiveIntensity: 1.55,
    });
  }
  if (spec.role === 'torso') {
    // Dual-tone shell: bright MJCF parts become brushed titanium, dark parts woven carbon.
    if (isBrightRgba(spec.rgba)) {
      return new THREE.MeshStandardMaterial({
        color: 0xc7ced9,
        metalness: 0.88,
        roughness: 0.34,
        emissive: 0x0ea5e9,
        emissiveIntensity: 0.05,
      });
    }
    return new THREE.MeshStandardMaterial({
      color: 0x161b24,
      metalness: 0.45,
      roughness: 0.52,
      emissive: 0x0ea5e9,
      emissiveIntensity: 0.08,
    });
  }
  if (spec.role === 'foot') {
    return new THREE.MeshStandardMaterial({
      color: 0x10b981,
      metalness: 0.42,
      roughness: 0.34,
      emissive: 0x10b981,
      emissiveIntensity: 0.55,
    });
  }
  if (spec.role === 'ball') {
    return new THREE.MeshStandardMaterial({
      color: 0xf97316,
      metalness: 0.62,
      roughness: 0.2,
      emissive: 0xff4500,
      emissiveIntensity: 1.35,
    });
  }
  if (spec.role === 'obstacle' && spec.name.startsWith('pillar_')) {
    // Slalom pillars glow in their MJCF neon colour.
    const neon = new THREE.Color(spec.rgba[0], spec.rgba[1], spec.rgba[2]);
    // toneMapped: false keeps the neon saturated instead of ACES-washing it to white.
    return new THREE.MeshStandardMaterial({
      color: 0x050814,
      metalness: 0.3,
      roughness: 0.25,
      emissive: neon,
      emissiveIntensity: 0.9,
      toneMapped: false,
    });
  }
  if (spec.role === 'obstacle' && spec.name.startsWith('ramp_')) {
    return new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      metalness: 0.62,
      roughness: 0.3,
      emissive: new THREE.Color(spec.rgba[0], spec.rgba[1], spec.rgba[2]),
      emissiveIntensity: 0.22,
    });
  }
  if (spec.role === 'obstacle') {
    return new THREE.MeshStandardMaterial({
      color: 0x334155,
      metalness: 0.56,
      roughness: 0.32,
      emissive: 0x0284c7,
      emissiveIntensity: 0.18,
    });
  }
  // Actuated or structural limb
  const baseColor =
    spec.actuatorIndex !== undefined
      ? 0x64748b
      : new THREE.Color(spec.rgba[0], spec.rgba[1], spec.rgba[2]).getHex();
  return new THREE.MeshStandardMaterial({
    color: baseColor,
    metalness: 0.72,
    roughness: 0.28,
    emissive: 0x06b6d4,
    emissiveIntensity: 0.1,
  });
}

export function cross2(ox: number, oy: number, ax: number, ay: number, bx: number, by: number): number {
  return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox);
}

/**
 * In-place 2D convex hull (Monotone Chain) writing up to MAX_HULL_VERTS points into outX / outY.
 * Zero per-frame heap allocations.
 */
export function computeConvexHull2D(
  ptsX: Float32Array,
  ptsY: Float32Array,
  count: number,
  idxScratch: Int32Array,
  lowerScratch: Int32Array,
  upperScratch: Int32Array,
  outX: Float32Array,
  outY: Float32Array,
): number {
  if (count <= 0) return 0;
  for (let i = 0; i < count; i++) idxScratch[i] = i;
  // Insertion sort (count <= 8 feet)
  for (let i = 1; i < count; i++) {
    const key = idxScratch[i];
    const kx = ptsX[key];
    const ky = ptsY[key];
    let j = i - 1;
    while (j >= 0) {
      const pj = idxScratch[j];
      if (ptsX[pj] > kx || (ptsX[pj] === kx && ptsY[pj] > ky)) {
        idxScratch[j + 1] = pj;
        j--;
      } else {
        break;
      }
    }
    idxScratch[j + 1] = key;
  }

  if (count <= 2) {
    for (let i = 0; i < count; i++) {
      outX[i] = ptsX[idxScratch[i]];
      outY[i] = ptsY[idxScratch[i]];
    }
    return count;
  }

  let lLen = 0;
  for (let i = 0; i < count; i++) {
    const p = idxScratch[i];
    while (lLen >= 2) {
      const a = lowerScratch[lLen - 2];
      const b = lowerScratch[lLen - 1];
      if (cross2(ptsX[a], ptsY[a], ptsX[b], ptsY[b], ptsX[p], ptsY[p]) <= 0) lLen--;
      else break;
    }
    lowerScratch[lLen++] = p;
  }

  let uLen = 0;
  for (let i = count - 1; i >= 0; i--) {
    const p = idxScratch[i];
    while (uLen >= 2) {
      const a = upperScratch[uLen - 2];
      const b = upperScratch[uLen - 1];
      if (cross2(ptsX[a], ptsY[a], ptsX[b], ptsY[b], ptsX[p], ptsY[p]) <= 0) uLen--;
      else break;
    }
    upperScratch[uLen++] = p;
  }

  let outLen = 0;
  for (let i = 0; i < lLen - 1 && outLen < MAX_HULL_VERTS; i++) {
    const p = lowerScratch[i];
    outX[outLen] = ptsX[p];
    outY[outLen] = ptsY[p];
    outLen++;
  }
  for (let i = 0; i < uLen - 1 && outLen < MAX_HULL_VERTS; i++) {
    const p = upperScratch[i];
    outX[outLen] = ptsX[p];
    outY[outLen] = ptsY[p];
    outLen++;
  }
  return outLen;
}

export function isPointInsideConvexPolygon(
  px: number,
  py: number,
  hullX: Float32Array,
  hullY: Float32Array,
  n: number,
): boolean {
  if (n === 0) return false;
  if (n === 1) return Math.hypot(px - hullX[0], py - hullY[0]) < 0.16;
  if (n === 2) {
    const dx = hullX[1] - hullX[0];
    const dy = hullY[1] - hullY[0];
    const len2 = dx * dx + dy * dy;
    const t = len2 > 1e-6 ? Math.max(0, Math.min(1, ((px - hullX[0]) * dx + (py - hullY[0]) * dy) / len2)) : 0;
    return Math.hypot(px - (hullX[0] + t * dx), py - (hullY[0] + t * dy)) < 0.16;
  }
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    if (cross2(hullX[i], hullY[i], hullX[j], hullY[j], px, py) < -0.02) {
      return false;
    }
  }
  return true;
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
 * Draws the LinkedIn-ready chapter banner ("GEN 1 · 0.37m" + chapter title) into a 1024x208 canvas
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
