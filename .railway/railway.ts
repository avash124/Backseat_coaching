// Railway settings for the production API, as code.
//
// Railway retired railway.json / railway.toml ("Config as Code") for new services,
// and stops reading them on 2026-12-01; this file is its replacement. Railway does
// not read it during deploys. Apply it by hand after a change (docs/ci-cd.md, "Deploy"):
//
//   npm install --prefix .railway     (once)
//   railway config plan               (from the repo root, with the project linked)
//   railway config apply
//
// Variables are deliberately not managed here: secrets stay out of the repository,
// and you set them in the dashboard. The list is in docs/ci-cd.md.
import { defineRailway, project, service } from "railway/iac";

export default defineRailway(() => {
  const api = service("api", {
    // No GitHub source: the CD job in .github/workflows/ci.yml uploads backend/ with
    // `railway up backend --path-as-root` once every CI job has passed. A push never
    // deploys by itself, and backend/ is the archive root, so no root directory is set.
    build: {
      builder: "DOCKERFILE",
      dockerfilePath: "Dockerfile",
    },
    deploy: {
      // Railway runs a Dockerfile service's start command without a shell, so
      // $PORT (which Railway sets) only expands inside `sh -c`.
      startCommand: '/bin/sh -c "exec uvicorn app.main:app --host 0.0.0.0 --port $PORT"',
      // Runs once per deploy, in its own container from the new image, with the
      // service's variables. If it fails, the deploy stops and the old version keeps serving.
      preDeployCommand: ["alembic upgrade head"],
      preDeployTimeoutSeconds: 300,
      // The new version takes traffic only once this answers 200.
      healthcheckPath: "/health",
      healthcheckTimeout: 120,
      restartPolicyType: "ON_FAILURE",
      restartPolicyMaxRetries: 5,
    },
  });

  return project("next-up", { resources: [api] });
});
