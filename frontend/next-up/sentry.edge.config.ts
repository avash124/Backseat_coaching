// Error reporting for the edge runtime (proxy and edge routes, if any are added).
// Loaded by instrumentation.ts.
import * as Sentry from "@sentry/nextjs";

import { SENTRY_DSN, sharedOptions } from "./sentry.shared.config";

if (SENTRY_DSN) {
  Sentry.init(sharedOptions);
}
