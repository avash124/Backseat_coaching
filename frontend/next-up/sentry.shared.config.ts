// Sentry options shared by the browser (instrumentation-client.ts), Node.js
// (sentry.server.config.ts) and edge (sentry.edge.config.ts) runtimes.
//
// Sentry is off unless NEXT_PUBLIC_SENTRY_DSN is set when the app is built. The app
// holds minors' game footage, so events carry as little as possible: no IP address
// or user fields, cookies, query strings, bodies or local variables, and no session
// replay. What was clicked is left out, because a button's label can name a game, and so a
// player. Emails and presigned-URL credentials that still turn up in a message or breadcrumb
// are replaced before an event is sent.
import type { Breadcrumb, BrowserOptions, Event } from "@sentry/nextjs";

// Read with a literal `process.env.NAME` so Next.js inlines it at build time.
export const SENTRY_DSN = process.env.NEXT_PUBLIC_SENTRY_DSN;

const EMAIL = /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g;
// A presigned S3 link is a credential until it expires: its query string holds the signature.
const AMZ_SECRET = /(X-Amz-(?:Signature|Credential|Security-Token)=)[^&\s"']+/gi;

// Copies plain objects and arrays, scrubbing every string. Anything else (class
// instances) is passed through untouched; `seen` handles shared and circular references.
function scrub(value: unknown, seen: Map<object, unknown>): unknown {
  if (typeof value === "string") {
    return value.replace(EMAIL, "[email]").replace(AMZ_SECRET, "$1[Filtered]");
  }
  if (value === null || typeof value !== "object") return value;
  if (seen.has(value)) return seen.get(value);
  if (Array.isArray(value)) {
    const copy: unknown[] = [];
    seen.set(value, copy);
    for (const item of value) copy.push(scrub(item, seen));
    return copy;
  }
  const proto = Object.getPrototypeOf(value);
  if (proto !== Object.prototype && proto !== null) return value;
  const copy: Record<string, unknown> = {};
  seen.set(value, copy);
  for (const [key, item] of Object.entries(value)) copy[key] = scrub(item, seen);
  return copy;
}

export function scrubEvent<T extends Event>(event: T): T {
  // SDK-internal state (scopes, the raw request); never sent, so left as it is.
  const { sdkProcessingMetadata, ...rest } = event;
  const scrubbed = scrub(rest, new Map()) as T;
  if (sdkProcessingMetadata) scrubbed.sdkProcessingMetadata = sdkProcessingMetadata;
  return scrubbed;
}

export const sharedOptions = {
  dsn: SENTRY_DSN,
  // Every category is listed: one left out defaults to being collected.
  dataCollection: {
    userInfo: false, // no IP address, no user fields
    cookies: false,
    httpHeaders: { request: { allow: ["user-agent"] }, response: false },
    httpBodies: [],
    urlQueryParams: false,
    databaseQueryData: false,
    queues: false,
    graphQL: { document: false, variables: false },
    genAI: { inputs: false, outputs: false },
    mcp: { inputs: false, outputs: false },
    stackFrameVariables: false,
  } satisfies NonNullable<BrowserOptions["dataCollection"]>,
  beforeBreadcrumb: (crumb: Breadcrumb) => (crumb.category?.startsWith("ui.") ? null : crumb),
  beforeSend: scrubEvent,
  // Tracing is off, so there are no spans now. If somebody turns it on, links end up in them too.
  beforeSendSpan: ((span) => scrub(span, new Map()) as typeof span) satisfies NonNullable<
    BrowserOptions["beforeSendSpan"]
  >,
};
