// Downloads and parses a tracking overlay off the main thread. For a full game
// (~108k frames, ~30 MB of JSON) JSON.parse plus flattening takes ~0.3 s on a
// fast desktop, long enough to stutter playback; here it only delays the boxes.
// Started by components/annotated-video.tsx with { url }; replies with
// OverlayWorkerMessage, transferring the typed arrays instead of copying them.

import { fetchOverlay, overlayTransfer, type OverlayWorkerMessage } from "./overlay";

const PROGRESS_EVERY_MS = 150;

function reply(message: OverlayWorkerMessage, transfer: Transferable[] = []) {
  self.postMessage(message, { transfer });
}

self.addEventListener("message", async (event: MessageEvent<{ url: string }>) => {
  let lastProgress = 0;
  try {
    const overlay = await fetchOverlay(event.data.url, (bytes) => {
      const now = performance.now();
      if (now - lastProgress < PROGRESS_EVERY_MS) return;
      lastProgress = now;
      reply({ type: "progress", bytes });
    });
    reply({ type: "done", overlay }, overlayTransfer(overlay));
  } catch (error) {
    reply({ type: "error", message: error instanceof Error ? error.message : String(error) });
  }
});
