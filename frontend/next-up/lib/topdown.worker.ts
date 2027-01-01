// Downloads and parses the court positions off the main thread, like overlay.worker.ts: for a full
// game that takes long enough to stutter playback. Started by components/court-view.tsx with
// { url }; replies with a TopdownWorkerMessage, transferring the typed arrays.

import { fetchTopdown, topdownTransfer, type TopdownWorkerMessage } from "./topdown";

function reply(message: TopdownWorkerMessage, transfer: Transferable[] = []) {
  self.postMessage(message, { transfer });
}

self.addEventListener("message", async (event: MessageEvent<{ url: string }>) => {
  try {
    const topdown = await fetchTopdown(event.data.url);
    reply({ type: "done", topdown }, topdownTransfer(topdown));
  } catch (error) {
    reply({ type: "error", message: error instanceof Error ? error.message : String(error) });
  }
});
