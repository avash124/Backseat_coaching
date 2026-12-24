// Server-side error reporting: Next.js calls register() once per server instance.
import * as Sentry from "@sentry/nextjs";

export async function register() {
  if (process.env.NEXT_RUNTIME === "nodejs") await import("./sentry.server.config");
  if (process.env.NEXT_RUNTIME === "edge") await import("./sentry.edge.config");
}

// Errors thrown while rendering server components, in route handlers and in server actions.
export const onRequestError = Sentry.captureRequestError;
