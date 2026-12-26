import type { Session } from "@supabase/supabase-js";

export interface AuthState {
  /** False when sign-in is turned off (NEXT_PUBLIC_AUTH_ENABLED is not "true"). */
  enabled: boolean;
  loading: boolean;
  session: Session | null;
  /** How often somebody has left, here or in another tab. Nothing on the page may outlive that. */
  departures: number;
  /** The user id of the one who left last. */
  lastUserId: string | null;
}

/**
 * The state once Supabase has reported a session, or that there is none. It also reports the same
 * person again, with a new token every hour and whenever they come back to the tab: that must not
 * count as leaving, or it would stop their upload.
 */
export function withSession(state: AuthState, session: Session | null): AuthState {
  const before = state.session?.user.id;
  const next = { ...state, loading: false, session };
  if (!before || before === session?.user.id) return next;
  return { ...next, departures: state.departures + 1, lastUserId: before };
}

/** Whether somebody else was signed in here before this person. */
export function isNewcomer({ session, lastUserId }: AuthState): boolean {
  return session !== null && lastUserId !== null && lastUserId !== session.user.id;
}
