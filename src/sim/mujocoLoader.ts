import loadMujoco, { type MainModule } from '@mujoco/mujoco';
import mujocoWasmUrl from '@mujoco/mujoco/mujoco.wasm?url';

let modulePromise: Promise<MainModule> | null = null;

const isNode = (): boolean => typeof process !== 'undefined' && Boolean(process.versions?.node);

/**
 * Loads the Google DeepMind MuJoCo 4.1.0 WASM module once and shares it across every env.
 * In Node (Vitest) Emscripten resolves the .wasm next to mujoco.js; in the browser / WebWorker
 * we point it at the Vite-emitted asset URL.
 */
export function loadMujocoModule(): Promise<MainModule> {
  if (!modulePromise) {
    const pending = isNode()
      ? loadMujoco()
      : loadMujoco({
          locateFile: (path: string) => (path.endsWith('.wasm') ? mujocoWasmUrl : path),
        });
    modulePromise = pending.catch((err: unknown) => {
      // Allow a later retry instead of caching a permanent failure.
      modulePromise = null;
      throw err;
    });
  }
  return modulePromise;
}
