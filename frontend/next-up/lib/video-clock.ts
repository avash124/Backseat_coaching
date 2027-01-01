/**
 * The time of the picture that a video shows, told to everything that is drawn to match it. They
 * all hear the same time in the same go, so the boxes and the court never show different moments.
 */
export interface VideoClock {
  /** The presented frame's time. */
  time(): number;
  /** Calls `listener` whenever another picture is shown, and once right away. */
  subscribe(listener: (time: number) => void): () => void;
  /** Starts following a video; returns how to stop. */
  attach(video: HTMLVideoElement): () => void;
}

export function createVideoClock(): VideoClock {
  const listeners = new Set<(time: number) => void>();
  let video: HTMLVideoElement | null = null;
  // The time of the frame on screen, where the browser reports it. On a paused video,
  // video.currentTime can be nearer to the next frame, and boxes would be drawn for that one.
  let frameTime: number | null = null;

  const time = () => frameTime ?? video?.currentTime ?? 0;
  const tell = () => {
    const now = time();
    for (const listener of listeners) listener(now);
  };
  // Until the frame it moves to is reported, currentTime is the best guess.
  const forgetFrame = () => {
    frameTime = null;
  };

  return {
    time,
    subscribe(listener) {
      listeners.add(listener);
      listener(time());
      return () => listeners.delete(listener);
    },
    attach(element) {
      video = element;
      // Frame-accurate where supported: the callback carries the presented frame's time.
      let stopLoop: () => void;
      if (typeof element.requestVideoFrameCallback === "function") {
        const onFrame = (_now: number, metadata: VideoFrameCallbackMetadata) => {
          frameTime = metadata.mediaTime;
          tell();
          handle = element.requestVideoFrameCallback(onFrame);
        };
        let handle = element.requestVideoFrameCallback(onFrame);
        stopLoop = () => element.cancelVideoFrameCallback(handle);
      } else {
        let handle = 0;
        const tick = () => {
          tell();
          handle = element.paused ? 0 : requestAnimationFrame(tick);
        };
        const start = () => {
          cancelAnimationFrame(handle);
          handle = requestAnimationFrame(tick);
        };
        element.addEventListener("play", start);
        if (!element.paused) start();
        stopLoop = () => {
          element.removeEventListener("play", start);
          cancelAnimationFrame(handle);
        };
      }

      // "emptied" comes when a new link replaces the old one, and the picture goes.
      const events = ["seeked", "pause", "loadedmetadata", "emptied"] as const;
      for (const name of events) element.addEventListener(name, tell);
      element.addEventListener("seeking", forgetFrame);
      tell();

      return () => {
        stopLoop();
        for (const name of events) element.removeEventListener(name, tell);
        element.removeEventListener("seeking", forgetFrame);
        forgetFrame();
        video = null;
      };
    },
  };
}
