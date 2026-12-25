import { describe, expect, it } from "vitest";

import { shouldRenewLink } from "@/lib/video-link";

const SECOND = 1000;
const HOUR = 3600 * SECOND;

describe("shouldRenewLink", () => {
  it("renews a link that worked until it expired", () => {
    expect(shouldRenewLink(0, 2 * SECOND, HOUR)).toBe(true);
    expect(shouldRenewLink(0, 2 * SECOND, 62 * SECOND)).toBe(true);
  });

  it("renews a link that expired before the coach first looked at the page", () => {
    expect(shouldRenewLink(0, null, HOUR)).toBe(true);
  });

  it("renews a link that expired soon after the coach first looked at the page", () => {
    expect(shouldRenewLink(0, HOUR - 10 * SECOND, HOUR)).toBe(true);
  });

  it("gives up on a video that never loaded, unless its link has expired", () => {
    expect(shouldRenewLink(0, null, 5 * SECOND)).toBe(false);
    expect(shouldRenewLink(0, null, HOUR - SECOND)).toBe(false);
  });

  it("gives up on a link that failed soon after it loaded", () => {
    expect(shouldRenewLink(0, 2 * SECOND, 61 * SECOND)).toBe(false);
  });

  it("renews again and again over a long session", () => {
    let givenAt = 0;
    for (let now = HOUR; now <= 4 * HOUR; now += HOUR) {
      expect(shouldRenewLink(givenAt, givenAt + 2 * SECOND, now)).toBe(true);
      givenAt = now;
    }
  });

  it.each([
    ["is damaged, so it loads and fails again", (now: number) => now],
    ["is gone, so it never loads", () => null],
  ])("asks for one new link at most when the video %s", (_, load) => {
    // The first link worked for two hours; each one after it fails within two seconds.
    let now = 2 * HOUR;
    let givenAt = 0;
    let loadedAt: number | null = 0;
    let renewals = 0;
    while (shouldRenewLink(givenAt, loadedAt, now) && renewals < 10) {
      renewals++;
      givenAt = now;
      loadedAt = load(now);
      now += 2 * SECOND;
    }
    expect(renewals).toBe(1);
  });
});
