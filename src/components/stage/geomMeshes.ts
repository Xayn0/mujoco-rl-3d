import * as THREE from 'three';
import type { GeomVisualSpec } from '../../types/rl3d';

/** Three.js geometry + PBR material for one MuJoCo geom, chosen from its shape and semantic role. */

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
