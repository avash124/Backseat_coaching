import { describe, expect, it } from "vitest";

import { sharedOptions } from "@/sentry.shared.config";

describe("what Sentry is told about the way to an error", () => {
  it("leaves out clicks and typing: the delete button's label has the film's name in it", () => {
    const message = 'button[aria-label="Delete Player Name vs Lincoln.mp4"]';
    expect(sharedOptions.beforeBreadcrumb({ category: "ui.click", message })).toBeNull();
    expect(sharedOptions.beforeBreadcrumb({ category: "ui.input", message })).toBeNull();
  });

  it("keeps the rest", () => {
    for (const crumb of [{ category: "navigation", data: { to: "/upload" } }, { message: "hi" }]) {
      expect(sharedOptions.beforeBreadcrumb(crumb)).toBe(crumb);
    }
  });
});
