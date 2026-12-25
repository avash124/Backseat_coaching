import { describe, expect, it } from "vitest";

import { formatBytes, formatDate, formatDuration, formatTime, humanize } from "@/lib/format";

describe("format", () => {
  it("humanizes snake_case labels", () => {
    expect(humanize("pick_and_roll")).toBe("Pick and roll");
    expect(humanize("made_2")).toBe("Made 2");
  });

  it("formats game clock times", () => {
    expect(formatTime(0)).toBe("0:00");
    expect(formatTime(75.9)).toBe("1:15");
    expect(formatTime(3725)).toBe("1:02:05");
  });

  it.each([
    [45, "45 sec"],
    [59.7, "1 min"],
    [301, "5 min"],
    [3570, "1 hr"],
    [3600, "1 hr"],
    [5530.2, "1 hr 32 min"],
    [7199, "2 hr"],
    [9180, "2 hr 33 min"],
  ])("says that a %d second game is %s long", (seconds, text) => {
    expect(formatDuration(seconds)).toBe(text);
  });

  it("formats dates in the coach's time zone", () => {
    // Built from local times, so this holds wherever the tests run.
    expect(formatDate(new Date(2026, 11, 22, 0, 5).toISOString())).toBe("Dec 22, 2026");
    expect(formatDate(new Date(2026, 11, 22, 23, 55).toISOString())).toBe("Dec 22, 2026");
  });

  it("formats file sizes", () => {
    expect(formatBytes(4.5 * 1024 ** 3)).toBe("4.5 GB");
    expect(formatBytes(300 * 1024 ** 2)).toBe("300 MB");
    expect(formatBytes(10)).toBe("1 MB");
  });
});
