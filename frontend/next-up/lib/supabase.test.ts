import type { Session } from "@supabase/supabase-js";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ApiError, api } from "@/lib/api";
import { signInErrorMessage } from "@/lib/sign-in";
import { getSupabase, signOut } from "@/lib/supabase";

// The real supabase-js, with sign-in on. Only the two servers are made up.
vi.mock("@/lib/config", () => ({ API_URL: "https://api.test", AUTH_ENABLED: true }));

type Answer = [status: number, body: unknown] | "offline" | "never";

const TOO_MANY: Answer = [429, { code: "over_request_rate_limit", message: "" }];
const NO_SUCH_TOKEN: Answer = [400, { code: "refresh_token_not_found", message: "" }];

let issued: number;
/** What Supabase answers when a token is to be renewed; null for a new one. */
let renewal: Answer | null;
/** What happens in the browser until that answer is there. */
let meanwhile: () => Promise<unknown>;
/** The same for somebody who signs in with a password. */
let passwordAnswer: Answer | null;
/** And to a browser that signs out. */
let signOutAnswer: Answer;
/** What the API answers to a token. */
let apiAnswer: (token: string | null) => Answer;
let requests: string[];
let unsubscribe: () => void;
let signedIn: boolean[];

function session(lifetime = 3600) {
  issued += 1;
  return {
    access_token: `token-${issued}`,
    refresh_token: `refresh-${issued}`,
    token_type: "bearer",
    expires_in: lifetime,
    expires_at: Math.floor(Date.now() / 1000) + lifetime,
    user: { id: "coach", email: "coach@example.test" },
  };
}

async function answer(url: string, headers: Headers): Promise<Answer> {
  if (url.startsWith("https://api.test")) {
    const token = headers.get("Authorization")?.replace("Bearer ", "") ?? null;
    requests.push(`api ${token}`);
    return apiAnswer(token);
  }
  requests.push(url.includes("/logout") ? "sign out" : url.split("grant_type=")[1]);
  if (url.includes("/logout")) return signOutAnswer;
  if (url.includes("grant_type=password") && passwordAnswer) return passwordAnswer;
  if (url.includes("refresh_token")) await meanwhile();
  return (url.includes("refresh_token") && renewal) || [200, session()];
}

beforeEach(async () => {
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_URL", "https://project.test");
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_ANON_KEY", "sb_publishable_example");
  vi.stubGlobal("fetch", async (url: string | URL, init?: RequestInit) => {
    const got = await answer(String(url), new Headers(init?.headers));
    if (got === "offline") throw new TypeError("Failed to fetch");
    if (got === "never") {
      return new Promise((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => reject(init.signal?.reason));
      });
    }
    return new Response(got[1] === null ? null : JSON.stringify(got[1]), {
      status: got[0],
      headers: { "X-Supabase-Api-Version": "2024-01-01" },
    });
  });
  issued = 0;
  requests = [];
  renewal = null;
  meanwhile = async () => {};
  passwordAnswer = null;
  signOutAnswer = [204, null];
  apiAnswer = () => [200, { videos: [] }];
  const { auth } = getSupabase();
  const { error } = await auth.signInWithPassword({ email: "coach@example.test", password: "x" });
  if (error) throw error;
  signedIn = [];
  unsubscribe = auth.onAuthStateChange((_event, now) => signedIn.push(now !== null)).data
    .subscription.unsubscribe;
  requests = [];
});

afterEach(async () => {
  unsubscribe();
  await getSupabase().auth.signOut({ scope: "local" });
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

const isSignedIn = async () => (await getSupabase().auth.getSession()).data.session !== null;

describe("a request with sign-in on", () => {
  it("carries the token of the person who is signed in", async () => {
    await api.listVideos();
    expect(requests).toEqual(["api token-1"]);
  });

  it("is sent again with a new token when the API refuses the old one", async () => {
    apiAnswer = (token) => (token === "token-1" ? [401, {}] : [200, { videos: [] }]);
    await expect(api.listVideos()).resolves.toEqual({ videos: [] });
    expect(requests).toEqual(["api token-1", "refresh_token", "api token-2"]);
    expect(await isSignedIn()).toBe(true);
  });

  it("signs the browser out when Supabase refuses to renew the session as well", async () => {
    apiAnswer = () => [401, {}];
    renewal = NO_SUCH_TOKEN;
    await expect(api.listVideos()).rejects.toMatchObject({ status: 401 });
    expect(await isSignedIn()).toBe(false);
    expect(signedIn.at(-1)).toBe(false); // which is what leads the page to the sign-in form
  });

  it("signs out a tab that missed the end of the session", async () => {
    apiAnswer = () => [401, {}];
    await getSupabase().auth.signOut({ scope: "local" });
    signedIn = [];
    await expect(api.listVideos()).rejects.toBeInstanceOf(ApiError);
    expect(signedIn).toEqual([false]);
  });

  it("gives up without signing anybody out when the API refuses new tokens too", async () => {
    apiAnswer = () => [401, {}];
    await expect(api.listVideos()).rejects.toMatchObject({ status: 401 });
    expect(requests).toEqual(["api token-1", "refresh_token", "api token-2"]);
    expect(await isSignedIn()).toBe(true);
  });

  it("isn't sent again for somebody who has signed in meanwhile", async () => {
    apiAnswer = (token) => (token === "token-1" ? [401, {}] : [200, { videos: [] }]);
    renewal = [200, { ...session(), user: { id: "next-coach" } }];
    await expect(api.listVideos()).rejects.toMatchObject({ status: 401 });
    expect(requests).toEqual(["api token-1", "refresh_token"]);
  });

  it("isn't sent for somebody who signs in while it waits for a new token", async () => {
    const { auth } = getSupabase();
    vi.setSystemTime(Date.now() + 2 * 3_600_000); // the token has expired
    try {
      meanwhile = async () => {
        await signOut({ access_token: "token-1" } as Session);
        passwordAnswer = [200, { ...session(), user: { id: "next-coach" } }];
        await auth.signInWithPassword({ email: "next@example.test", password: "x" });
      };
      await expect(api.listVideos()).rejects.toThrow("Somebody else signed in");
      expect(requests.filter((request) => request.startsWith("api"))).toEqual([]);
      expect((await auth.getSession()).data.session?.user.id).toBe("next-coach");
    } finally {
      vi.useRealTimers();
    }
  });

  it("signs nobody out while Supabase can't tell", async () => {
    apiAnswer = () => [401, {}];
    renewal = TOO_MANY;
    await expect(api.listVideos()).rejects.toMatchObject({ code: "over_request_rate_limit" });
    expect(await isSignedIn()).toBe(true);
  });

  it("signs nobody out when the API is broken", async () => {
    apiAnswer = () => [503, { detail: "Can't check the sign-in right now" }];
    await expect(api.listVideos()).rejects.toMatchObject({ status: 503 });
    expect(requests).toEqual(["api token-1"]);
    expect(await isSignedIn()).toBe(true);
  });

  it("waits with a session that can't be renewed now, and goes on once Supabase is back", async () => {
    vi.useFakeTimers({ now: Date.now() + 2 * 3_600_000 }); // the token has expired
    try {
      renewal = "offline";
      const request = expect(api.listVideos()).rejects.toMatchObject({
        name: "AuthRetryableFetchError",
      });
      await vi.runAllTimersAsync(); // supabase-js tries for a while
      await request;
      expect(requests).not.toContain("api null");
      expect(signedIn).not.toContain(false);

      // Supabase is back. Fails if a new supabase-js remembers failures in another field than the
      // one that lib/supabase.ts resets.
      renewal = null;
      await expect(api.listVideos()).resolves.toEqual({ videos: [] });
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("signing out", () => {
  const current = async () => {
    const { data } = await getSupabase().auth.getSession();
    if (!data.session) throw new Error("nobody is signed in");
    return data.session;
  };

  it("ends the session here, and at Supabase", async () => {
    await signOut(await current());
    expect(requests).toEqual(["sign out"]);
    expect(await isSignedIn()).toBe(false);
    expect(signedIn.at(-1)).toBe(false);
  });

  it.each(["offline", "never", [503, {}]] as Answer[])(
    "takes no time when the token has run out and Supabase is away (%s)",
    async (answer) => {
      const session = await current();
      renewal = signOutAnswer = answer;
      vi.useFakeTimers({ now: Date.now() + 12 * 3_600_000 });
      try {
        void signOut(session);
        await vi.advanceTimersByTimeAsync(0); // what is ready, but no waiting
        expect(signedIn.at(-1)).toBe(false);
        expect(await isSignedIn()).toBe(false);
        expect(requests).toEqual(["sign out"]); // and nothing was renewed
      } finally {
        vi.useRealTimers();
      }
    },
  );
});

it("doesn't wait for ever for a sign-in service that never answers", async () => {
  const soon = AbortSignal.timeout(20);
  const timeout = vi.spyOn(AbortSignal, "timeout").mockReturnValue(soon);
  try {
    passwordAnswer = "never";
    const { error } = await getSupabase().auth.signInWithPassword({
      email: "coach@example.test",
      password: "x",
    });
    expect(signInErrorMessage(error)).toMatch(/couldn't reach the sign-in service/);
    expect(timeout).toHaveBeenCalledWith(15_000);
  } finally {
    timeout.mockRestore();
  }
});
