// Railway settings for the production API, as code.
//
// It replaces railway.json / railway.toml ("Config as Code"), which new services can't use and
// which Railway stops reading on 2027-01-01. Railway doesn't read this file during a deploy.
// Apply it by hand after a change, from the repo root, with the project linked
// (docs/ci-cd.md, "Deploy"):
//
//   npm install --prefix .railway     (once)
//   npx @railway/cli@5.91.2 config plan
//   npx @railway/cli@5.91.2 config apply
import { defineRailway, project, service } from "railway/iac";

export default defineRailway(() => {
  const api = service("api", {
    // No GitHub source: the deploy job in .github/workflows/ci.yml uploads backend/ with
    // `railway up backend --path-as-root` once every CI job has passed. A push never
    // deploys by itself, and backend/ is the archive root, so no root directory is set.
    build: {
      builder: "DOCKERFILE",
      dockerfilePath: "Dockerfile",
    },
    // No start command: Railway then runs the image's own CMD, the same as CI tries.
    deploy: {
      // Runs once per deploy, in its own container from the new image, with the
      // service's variables. If it fails, the deploy stops and the old version keeps serving.
      preDeployCommand: ["alembic upgrade head"],
      preDeployTimeoutSeconds: 300,
      // The new version takes traffic only once this answers 200.
      healthcheckPath: "/health",
      healthcheckTimeout: 120,
      // The old version runs on until all traffic has moved, and may then finish what it is
      // doing: confirming a large upload takes minutes. Without these two it is killed at once.
      // Railway's proxy gives up on a silent request after 5 minutes, so more has no use.
      overlapSeconds: 15,
      drainingSeconds: 300,
      restartPolicyType: "ON_FAILURE",
      restartPolicyMaxRetries: 5,
    },
  });

  return project("next-up", {
    // The service's variables hold secrets, so they are set in Railway's dashboard. Without
    // this line the file owns them too, and `config plan` objects to every one it doesn't list.
    variables: { managed: false },
    resources: [api],
  });
});
