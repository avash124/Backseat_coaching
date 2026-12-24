// Error reporting for the Node.js server runtime. Loaded by instrumentation.ts.
import * as Sentry from "@sentry/nextjs";

import { SENTRY_DSN, sharedOptions } from "./sentry.shared.config";

if (SENTRY_DSN) {
  Sentry.init(sharedOptions);
}
