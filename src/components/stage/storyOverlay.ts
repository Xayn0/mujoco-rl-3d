import * as THREE from 'three';
import type { EvolutionStoryRuntime } from '../../rl/evolutionStory';
import { ROBOT_META_3D, type RobotId3D } from '../../types/rl3d';
import type { Disposable } from './constants';
import { STORY_BANNER_HEIGHT, STORY_BANNER_WIDTH, drawStoryBanner, storyAccent } from './textures';

const SEGMENTS = 4;

/**
 * Evolution Story chapter banner + 4-segment progress strip, drawn as a second orthographic pass
 * inside the WebGL frame so it also appears in captured PNGs.
 */
export function createStoryOverlay(width: number, height: number, disposables: Disposable[]) {
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(0, width, height, 0, -10, 10);
  const bannerCanvas = document.createElement('canvas');
  bannerCanvas.width = STORY_BANNER_WIDTH;
  bannerCanvas.height = STORY_BANNER_HEIGHT;
  const bannerCtx = bannerCanvas.getContext('2d');
  const bannerTex = new THREE.CanvasTexture(bannerCanvas);
  bannerTex.colorSpace = THREE.SRGBColorSpace;
  const plane = new THREE.PlaneGeometry(1, 1);
  const bannerMat = new THREE.MeshBasicMaterial({
    map: bannerTex,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    toneMapped: false,
  });
  const segBgMat = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.16,
    depthTest: false,
    depthWrite: false,
    toneMapped: false,
  });
  disposables.push(bannerTex, plane, bannerMat, segBgMat);
  const bannerMesh = new THREE.Mesh(plane, bannerMat);
  scene.add(bannerMesh);
  const segBgs: THREE.Mesh[] = [];
  const segFills: Array<{ mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial }> = [];
  for (let i = 0; i < SEGMENTS; i++) {
    const bg = new THREE.Mesh(plane, segBgMat);
    scene.add(bg);
    segBgs.push(bg);
    const mat = new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false, depthWrite: false, toneMapped: false });
    disposables.push(mat);
    const fill = new THREE.Mesh(plane, mat);
    fill.renderOrder = 2;
    scene.add(fill);
    segFills.push({ mesh: fill, mat });
  }

  const layout = { segLeft: [0, 0, 0, 0], segW: 0, segY: 0, segH: 6 };
  let drawnStages: EvolutionStoryRuntime['stages'] | null = null;
  let drawnIndex = -1;
  let drawnRobot: RobotId3D | null = null;
  let visible = false;

  const resize = (w: number, h: number) => {
    camera.left = 0;
    camera.right = w;
    camera.top = h;
    camera.bottom = 0;
    camera.updateProjectionMatrix();
    const bw = Math.min(w * 0.92, 640);
    const bh = bw * (STORY_BANNER_HEIGHT / STORY_BANNER_WIDTH);
    const topInset = w < 480 ? 112 : 76;
    const by = h - topInset - bh / 2;
    bannerMesh.scale.set(bw, bh, 1);
    bannerMesh.position.set(w / 2, by, 0);
    const gap = 6;
    const segW = (bw - gap * (SEGMENTS - 1)) / SEGMENTS;
    const segH = Math.max(5, Math.round(bh * 0.05));
    const segY = by - bh / 2 - 8 - segH / 2;
    const left = w / 2 - bw / 2;
    for (let i = 0; i < SEGMENTS; i++) {
      const x0 = left + i * (segW + gap);
      layout.segLeft[i] = x0;
      segBgs[i].scale.set(segW, segH, 1);
      segBgs[i].position.set(x0 + segW / 2, segY, 0);
    }
    layout.segW = segW;
    layout.segY = segY;
    layout.segH = segH;
  };
  resize(width, height);

  return {
    resize,
    /** Redraws the banner only when the chapter or robot changes; progress fills update every frame. */
    update(story: EvolutionStoryRuntime | null, robotId: RobotId3D): void {
      visible = !!story && story.stages.length > 0;
      if (!story || !visible) return;
      const idx = Math.max(0, Math.min(story.stages.length - 1, story.index));
      if (story.stages !== drawnStages || idx !== drawnIndex || robotId !== drawnRobot) {
        drawnStages = story.stages;
        drawnIndex = idx;
        drawnRobot = robotId;
        if (bannerCtx) {
          drawStoryBanner(bannerCtx, story.stages[idx], idx, story.stages.length, ROBOT_META_3D[robotId].name);
          bannerTex.needsUpdate = true;
        }
      }
      const { segLeft, segW, segY, segH } = layout;
      for (let i = 0; i < segFills.length; i++) {
        const st = story.stages[i];
        const fill = i < idx ? 1 : i === idx && st ? Math.max(0, Math.min(1, story.elapsed / st.durationSec)) : 0;
        const seg = segFills[i];
        seg.mesh.visible = fill > 0.001 && !!st;
        if (!st) continue;
        seg.mat.color.set(storyAccent(st.key));
        const fw = Math.max(0.5, segW * fill);
        seg.mesh.scale.set(fw, segH, 1);
        seg.mesh.position.set(segLeft[i] + fw / 2, segY, 0);
      }
    },
    /** Composites the overlay over the already rendered 3D frame (call after the main pass). */
    render(renderer: THREE.WebGLRenderer): void {
      if (!visible) return;
      renderer.clearDepth();
      renderer.render(scene, camera);
    },
  };
}
