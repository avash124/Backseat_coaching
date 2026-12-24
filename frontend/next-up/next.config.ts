import { withSentryConfig } from "@sentry/nextjs/config";
import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  /* config options here */
};

// Source maps are made, uploaded to Sentry and then deleted from the build output
// only when SENTRY_AUTH_TOKEN is set (in CI). Without it, as in a local build or
// the CI frontend job, the build makes none and contacts no Sentry API.
export default withSentryConfig(nextConfig, {
  org: process.env.SENTRY_ORG,
  project: process.env.SENTRY_PROJECT,
  authToken: process.env.SENTRY_AUTH_TOKEN,
  sourcemaps: { disable: !process.env.SENTRY_AUTH_TOKEN },
  silent: !process.env.CI,
  telemetry: false,
  bundleSizeOptimizations: {
    excludeDebugStatements: true,
    // Session replay is never turned on, so its code can go.
    excludeReplayIframe: true,
    excludeReplayShadowDom: true,
    excludeReplayWorker: true,
  },
});
