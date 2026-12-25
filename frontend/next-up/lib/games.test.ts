import { describe, expect, it } from "vitest";

import type { Video, VideoStatus } from "@/lib/api";
import { DELETE_WARNING, STATUS_TEXT, runningJobs } from "@/lib/games";

const STATUSES: VideoStatus[] = ["uploading", "processing", "done", "failed"];

function game(status: VideoStatus, job_id: string | null): Video {
  return {
    id: `video-${job_id}`,
    filename: "game.mp4",
    status,
    created_at: "2026-12-22T15:30:00Z",
    duration_s: null,
    job_id,
    can_retry: status === "failed",
  };
}

describe("wording", () => {
  it("tells the four states apart", () => {
    expect(new Set(STATUSES.map((status) => STATUS_TEXT[status])).size).toBe(4);
  });

  it.each(STATUSES)("says that deleting a game that is %s can't be undone", (status) => {
    expect(DELETE_WARNING[status]).toContain("deleted");
    expect(DELETE_WARNING[status]).toContain("can't be undone");
  });

  it("says what is lost in each state", () => {
    expect(DELETE_WARNING.done).toContain("player tracking");
    expect(DELETE_WARNING.processing).toContain("analysis will stop");
    expect(DELETE_WARNING.failed).toContain("upload it again");
    expect(DELETE_WARNING.uploading).toContain("start the upload over");
  });
});

describe("runningJobs", () => {
  it("lists the jobs of games being analyzed, and no others", () => {
    const videos = [
      game("processing", "a"),
      game("done", "b"),
      game("failed", "c"),
      game("uploading", null),
      game("processing", "d"),
    ];
    expect(runningJobs(videos)).toEqual(["a", "d"]);
  });

  it("is empty when nothing is being analyzed", () => {
    expect(runningJobs([])).toEqual([]);
    expect(runningJobs([game("done", "b"), game("failed", "c")])).toEqual([]);
  });
});
