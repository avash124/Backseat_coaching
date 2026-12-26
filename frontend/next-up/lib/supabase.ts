import {
  createClient,
  isAuthApiError,
  isAuthRetryableFetchError,
  isAuthSessionMissingError,
  type Session,
  type SupabaseClient,
} from "@supabase/supabase-js";

import { AUTH_ENABLED } from "@/lib/config";

const ANSWER_WITHIN_MS = 15_000;

let client: SupabaseClient | undefined;

// Created on first use so the app builds and runs without Supabase settings
// while sign-in is turned off.
export function getSupabase(): SupabaseClient {
  if (!client) {
    const url = process.env.NEXT_PUBLIC_SUPABASE_URL;
    const anonKey = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;
    if (!url || !anonKey) {
      throw new Error(
        "NEXT_PUBLIC_AUTH_ENABLED is true but NEXT_PUBLIC_SUPABASE_URL or " +
          "NEXT_PUBLIC_SUPABASE_ANON_KEY is not set.",
      );
    }
    client = createClient(url, anonKey, {
      // Otherwise any link with a session in it would sign its reader in. Somebody with an account
      // could make coaches upload their film to it that way. Invitations by email will need this.
      auth: { detectSessionInUrl: false },
      global: {
        // supabase-js would wait for ever for a server that never answers, and the coach with it.
        fetch: (input, init) =>
          fetch(input, { ...init, signal: AbortSignal.timeout(ANSWER_WITHIN_MS) }),
      },
    });
  }
  return client;
}

/** Whoever is signed in here at this moment, without waiting for a new token. */
async function currentUserId(): Promise<string | undefined> {
  const { auth } = getSupabase();
  const stored = await auth["storage"].getItem(auth["storageKey"]);
  return stored ? JSON.parse(stored).user.id : undefined;
}

export async function getSession(): Promise<Session | null> {
  if (!AUTH_ENABLED) return null;
  const userId = await currentUserId();
  const { data, error } = await getSupabase().auth.getSession();
  // It had to be renewed and Supabase couldn't be reached. Without a token, the API would answer
  // as if nobody was signed in.
  if (error) throw forgotten(error);
  // Renewing it can take a while. What one person has asked for must not go out as somebody else's.
  if (data.session && data.session.user.id !== userId) throw new Error("Somebody else signed in");
  return data.session;
}

/**
 * A session with a new token once the API has refused the current one, for example because this
 * computer's clock is slow. If Supabase refuses too, the session is over: this browser is signed
 * out, and there is none. Throws if Supabase can't tell, because then nobody may be signed out.
 */
export async function renewSession(): Promise<Session | null> {
  const { auth } = getSupabase();
  const { data, error } = await auth.refreshSession();
  if (data.session) return data.session;
  const refused =
    isAuthSessionMissingError(error) || (isAuthApiError(error) && error.status !== 429);
  if (!refused) throw forgotten(error);
  await auth.signOut({ scope: "local" });
  return null;
}

/**
 * Signs this browser out, but not the coach's other devices. It has to happen at once: the next
 * person may sit down at this computer in a moment. If the token has run out, supabase-js would
 * first try to renew it, for half a minute when Supabase is away. So the session is thrown away
 * before supabase-js looks, and Supabase is told afterwards.
 */
export async function signOut({ access_token }: Session): Promise<void> {
  const { auth } = getSupabase();
  await auth["storage"].removeItem(auth["storageKey"]);
  await auth.signOut({ scope: "local" });
  await auth.admin.signOut(access_token, "local");
}

/**
 * supabase-js repeats a failed renewal for a minute without asking again. An upload would give up
 * meanwhile, and "Try again" would do nothing, although Supabase is back.
 */
function forgotten<T>(error: T): T {
  if (isAuthRetryableFetchError(error)) getSupabase().auth["lastRefreshFailure"] = null;
  return error;
}
