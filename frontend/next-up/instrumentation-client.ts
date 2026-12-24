// Browser error reporting. Runs before the app becomes interactive.
// No session replay: recordings of the upload and results pages would capture
// minors' game footage and names.
import * as Sentry from "@sentry/nextjs";

import { SENTRY_DSN, sharedOptions } from "./sentry.shared.config";

if (SENTRY_DSN) {
  Sentry.init(sharedOptions);
}

export const onRouterTransitionStart = Sentry.captureRouterTransitionStart;
