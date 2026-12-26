"use client";

import { isAuthRetryableFetchError } from "@supabase/supabase-js";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useState } from "react";

import { AuthProvider } from "@/components/auth";
import { ApiError } from "@/lib/api";

/** Sign-in on the outside, because it starts everything inside anew when somebody leaves. */
export function Providers({ children }: { children: React.ReactNode }) {
  return (
    <AuthProvider>
      <QueryProvider>{children}</QueryProvider>
    </AuthProvider>
  );
}

function QueryProvider({ children }: { children: React.ReactNode }) {
  const [queryClient] = useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: {
            // Retry network and server errors, not refusals like 401 or 404. If Supabase is away,
            // supabase-js has already tried for half a minute.
            retry: (count, error) =>
              count < 3 &&
              !(error instanceof ApiError && error.status < 500) &&
              !isAuthRetryableFetchError(error),
          },
        },
      }),
  );
  return <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>;
}
