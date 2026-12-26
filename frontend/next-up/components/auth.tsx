"use client";

import { usePathname, useRouter } from "next/navigation";
import { createContext, Fragment, useContext, useEffect, useState } from "react";

import { AUTH_ENABLED } from "@/lib/config";
import { type AuthState, withSession } from "@/lib/session";
import { getSupabase } from "@/lib/supabase";

const INITIAL_STATE: AuthState = {
  enabled: AUTH_ENABLED,
  loading: AUTH_ENABLED,
  session: null,
  departures: 0,
  lastUserId: null,
};

const AuthContext = createContext(INITIAL_STATE);

export function useAuth() {
  return useContext(AuthContext);
}

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [state, setState] = useState(INITIAL_STATE);

  useEffect(() => {
    if (!AUTH_ENABLED) return;
    // Fires straight away with the stored session, then on every change.
    const { data } = getSupabase().auth.onAuthStateChange((_event, session) => {
      setState((state) => withSession(state, session));
    });
    return () => data.subscription.unsubscribe();
  }, []);

  // When somebody leaves, everything below starts anew in the same moment, so that nothing of
  // theirs stays: no loaded games, no running upload.
  return (
    <AuthContext.Provider value={state}>
      <Fragment key={state.departures}>{children}</Fragment>
    </AuthContext.Provider>
  );
}

/** Sends signed-out visitors to the sign-in page. Does nothing when sign-in is off. */
export function RequireAuth({ children }: { children: React.ReactNode }) {
  const { enabled, loading, session } = useAuth();
  const router = useRouter();
  const pathname = usePathname();
  const signedOut = enabled && !loading && !session;

  useEffect(() => {
    if (signedOut) router.replace(`/login?next=${encodeURIComponent(pathname)}`);
  }, [signedOut, router, pathname]);

  if (enabled && !session) return <p className="text-muted-foreground">Loading…</p>;
  return children;
}
