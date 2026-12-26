import { AuthApiError, AuthRetryableFetchError, AuthWeakPasswordError } from "@supabase/supabase-js";
import { describe, expect, it } from "vitest";

import { returnPath, signInErrorMessage } from "@/lib/sign-in";

const said = (code: string | undefined, status = 400) =>
  signInErrorMessage(new AuthApiError("Supabase's own words", status, code));

describe("signInErrorMessage", () => {
  it("explains what a person can do something about", () => {
    expect(said("signup_disabled", 422)).toMatch(/by invitation only/);
    expect(said("invalid_credentials")).toMatch(/don't match/);
    expect(said("email_not_confirmed")).toMatch(/isn't confirmed/);
    expect(said("over_request_rate_limit", 429)).toMatch(/wait a few minutes/);
    expect(said("over_email_send_rate_limit", 429)).toMatch(/wait a few minutes/);
    expect(signInErrorMessage(new AuthWeakPasswordError("", 422, ["length"]))).toMatch(/longer/);
  });

  it("tells a missing connection from a broken service", () => {
    expect(signInErrorMessage(new AuthRetryableFetchError("", 0))).toMatch(/internet connection/);
    expect(signInErrorMessage(new AuthRetryableFetchError("", 503))).toMatch(/isn't working/);
  });

  it("doesn't tell whether an email address has an account", () => {
    // A banned person is told so before the password is checked.
    expect(said("user_banned")).toBe(said("invalid_credentials"));
    const unknown = said("something_new");
    for (const code of ["user_already_exists", "email_exists", "user_not_found", undefined]) {
      expect(said(code, 422)).toBe(unknown);
    }
  });

  it("never shows a message that wasn't written for a coach", () => {
    for (const error of [new Error("Supabase's own words"), "Supabase's own words", null]) {
      expect(signInErrorMessage(error)).toMatch(/That didn't work/);
    }
    expect(said("something_new")).not.toContain("Supabase");
  });
});

describe("returnPath", () => {
  it("goes back to where somebody was", () => {
    const paths = ["/videos", "/jobs/6f1c2a4e-0d5b-4c3a-9b8e-1f2a3b4c5d6e", "/upload"];
    for (const path of paths) expect(returnPath(path)).toBe(path);
  });

  it.each([
    null,
    "",
    "/",
    "https://evil.example",
    "//evil.example",
    "/\\evil.example",
    "/\t/evil.example", // browsers drop the tab
    "/\n/evil.example",
    "/.//evil.example",
    "/videos/..//evil.example",
    "/%09/evil.example",
    "javascript:alert(1)",
    "videos",
    "/videos\n",
    "/videos?a=b",
  ])("ignores %j", (next) => {
    expect(returnPath(next)).toBe("/upload");
  });
});
