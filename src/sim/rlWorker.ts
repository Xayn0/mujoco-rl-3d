/**
 * Dedicated module WebWorker running MuJoCo WASM + RL3DTrainer off the UI thread.
 * All logic lives in RLWorkerHost so the in-process fallback behaves identically.
 */
import { loadMujocoModule } from './mujocoLoader';
import { RLWorkerHost, type RLWorkerRequest, type RLWorkerResponse } from './rlWorkerHost';

interface WorkerScope {
  postMessage(message: RLWorkerResponse): void;
  onmessage: ((event: MessageEvent<RLWorkerRequest>) => void) | null;
}

const scope = self as unknown as WorkerScope;
const host = new RLWorkerHost();

// Start fetching / compiling the WASM immediately; the first request awaits the cached promise.
void loadMujocoModule().catch(() => {
  // Surfaced per request by MujocoRobotEnv.create, which retries the load.
});

scope.onmessage = (event) => {
  const req = event.data;
  if (!req || typeof req !== 'object' || typeof req.id !== 'number') return;
  void host.dispatch(req, (msg) => scope.postMessage(msg));
};
