import { describe, expect, it, vi } from "vitest";

import { createVideoClock } from "@/lib/video-clock";

/** A video that shows a picture when told to. */
class FakeVideo extends EventTarget {
  currentTime = 0;
  paused = true;
  callbacks = new Map<number, VideoFrameRequestCallback>();
  private handles = 0;
  requestVideoFrameCallback(callback: VideoFrameRequestCallback) {
    this.callbacks.set(++this.handles, callback);
    return this.handles;
  }
  cancelVideoFrameCallback(handle: number) {
    this.callbacks.delete(handle);
  }
  present(mediaTime: number) {
    const due = [...this.callbacks.values()];
    this.callbacks.clear();
    for (const callback of due) callback(0, { mediaTime } as VideoFrameCallbackMetadata);
  }
}

function setup() {
  const video = new FakeVideo();
  const clock = createVideoClock();
  const detach = clock.attach(video as unknown as HTMLVideoElement);
  return { video, clock, detach };
}

describe("createVideoClock", () => {
  it("tells everybody the same time, that of the picture and not of the player", () => {
    const { video, clock } = setup();
    const [boxes, court] = [vi.fn(), vi.fn()];
    clock.subscribe(boxes);
    clock.subscribe(court);
    // The player's time goes on while the listeners are being told.
    boxes.mockImplementation(() => (video.currentTime += 0.01));
    video.currentTime = 1.02;
    video.present(1);
    expect(boxes).toHaveBeenLastCalledWith(1);
    expect(court).toHaveBeenLastCalledWith(1);
    video.present(1.033);
    expect(court).toHaveBeenLastCalledWith(1.033);
    expect(clock.time()).toBe(1.033);
  });

  it("tells a newcomer at once, as when the positions arrive on a paused video", () => {
    const { video, clock } = setup();
    video.currentTime = 2.03;
    video.present(2);
    const listener = vi.fn();
    clock.subscribe(listener);
    expect(listener).toHaveBeenCalledExactlyOnceWith(2);
  });

  it("uses the player's time after a jump until the picture is reported", () => {
    const { video, clock } = setup();
    const listener = vi.fn();
    clock.subscribe(listener);
    video.present(2);
    video.currentTime = 50;
    video.dispatchEvent(new Event("seeking"));
    video.dispatchEvent(new Event("seeked"));
    expect(listener).toHaveBeenLastCalledWith(50);
    video.present(49.99);
    expect(listener).toHaveBeenLastCalledWith(49.99);
  });

  it("stops when told to", () => {
    const { video, clock, detach } = setup();
    const [gone, stays] = [vi.fn(), vi.fn()];
    clock.subscribe(gone)();
    clock.subscribe(stays);
    gone.mockClear();
    stays.mockClear();
    video.present(1);
    expect(gone).not.toHaveBeenCalled();
    expect(stays).toHaveBeenCalledOnce();
    detach();
    expect(video.callbacks.size).toBe(0);
    video.dispatchEvent(new Event("seeked"));
    expect(stays).toHaveBeenCalledOnce();
  });
});
