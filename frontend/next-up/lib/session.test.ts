import type { Session } from "@supabase/supabase-js";
import { describe, expect, it } from "vitest";

import { type AuthState, isNewcomer, withSession } from "@/lib/session";

const start: AuthState = {
  enabled: true,
  loading: true,
  session: null,
  departures: 0,
  lastUserId: null,
};
const session = (id: string, token = "token") =>
  ({ access_token: token, user: { id } }) as Session;
/** The state after Supabase has reported these sessions, one after the other. */
const after = (...sessions: (Session | null)[]) => sessions.reduce(withSession, start);

describe("withSession", () => {
  it("isn't loading any more once Supabase has answered", () => {
    expect(after(null)).toEqual({ ...start, loading: false });
    expect(after(session("a"))).toEqual({ ...start, loading: false, session: session("a") });
  });

  it("takes a new token without counting it as leaving", () => {
    const state = after(session("a", "first"), session("a", "second"), session("a", "third"));
    expect(state.session?.access_token).toBe("third");
    expect(state.departures).toBe(0);
  });

  it("counts everybody who leaves, whether or not somebody else takes over directly", () => {
    expect(after(session("a"), null).departures).toBe(1);
    expect(after(session("a"), session("b")).departures).toBe(1);
    expect(after(session("a"), null, session("b")).departures).toBe(1);
    expect(after(session("a"), null, null, session("a"), session("b")).departures).toBe(2);
  });
});

describe("isNewcomer", () => {
  it("is true only for somebody who comes after another person", () => {
    expect(isNewcomer(after(session("a")))).toBe(false);
    expect(isNewcomer(after(session("a"), null))).toBe(false);
    expect(isNewcomer(after(session("a"), null, session("a")))).toBe(false);
    expect(isNewcomer(after(session("a"), null, session("b")))).toBe(true);
    expect(isNewcomer(after(session("a"), session("b")))).toBe(true);
  });
});
