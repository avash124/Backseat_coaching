import { withSentryConfig } from "@sentry/nextjs/config";
import type { NextConfig } from "next";

import { deploymentProblems } from "./lib/deployment";

// `vercel build` sets VERCEL. The build in CI and a local one don't, and need no settings.
if (process.env.VERCEL) {
  const problems = deploymentProblems(process.env);
  if (problems.length > 0) {
    throw new Error(`The site can't go live with these settings:\n- ${problems.join("\n- ")}`);
  }
}

// Set by the deploy job, which looks for it on the live site: is this really the new version?
const version = process.env.DEPLOY_VERSION;

const nextConfig: NextConfig = {
  poweredByHeader: false,
  // The site is private: search engines stay out, no other site may frame it, and links to other
  // sites don't say which game somebody was looking at. There is no robots.txt on purpose: a search
  // engine that may not open a page never sees its noindex, and can still list the address.
  headers: async () => [
    {
      source: "/:path*",
      headers: [
        { key: "X-Robots-Tag", value: "noindex, nofollow" },
        { key: "X-Content-Type-Options", value: "nosniff" },
        { key: "Referrer-Policy", value: "no-referrer" },
        {
          key: "Content-Security-Policy",
          value: "frame-ancestors 'none'; base-uri 'self'; object-src 'none'; form-action 'self'",
        },
        ...(version ? [{ key: "X-Commit", value: version }] : []),
      ],
    },
  ],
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
