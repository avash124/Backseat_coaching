import { expect, it } from "vitest";

import type { VideoResults } from "@/lib/api";
import { finishedResults } from "@/lib/results";

it("shows what is new without starting the video over", () => {
  const shown: VideoResults = {
    video_id: "v",
    status: "processing",
    video_url: "https://s3.test/game.mp4?signed=1",
    overlay_url: null,
    topdown_url: null,
    plays: [],
  };
  const now: VideoResults = {
    ...shown,
    status: "done",
    video_url: "https://s3.test/game.mp4?signed=2",
    overlay_url: "https://s3.test/overlay.json",
    topdown_url: "https://s3.test/topdown.json",
  };
  expect(finishedResults(shown, now)).toEqual({ ...now, video_url: shown.video_url });
  expect(finishedResults({ ...shown, video_url: null }, now)).toEqual(now);
});
