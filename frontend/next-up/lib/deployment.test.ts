import { describe, expect, it } from "vitest";

import { deploymentProblems } from "@/lib/deployment";

const good = {
  NEXT_PUBLIC_API_URL: "https://api.example.com",
  NEXT_PUBLIC_AUTH_ENABLED: "true",
  NEXT_PUBLIC_SUPABASE_URL: "https://project.supabase.co",
  NEXT_PUBLIC_SUPABASE_ANON_KEY: "sb_publishable_example",
};
// The older kind of key is a JWT that names its role.
const jwtKey = (role: string) =>
  `e30.${Buffer.from(JSON.stringify({ iss: "supabase", role })).toString("base64url")}.signature`;

describe("deploymentProblems", () => {
  it("accepts a complete set, with either kind of public key", () => {
    expect(deploymentProblems(good)).toEqual([]);
    const older = { ...good, NEXT_PUBLIC_SUPABASE_ANON_KEY: jwtKey("anon") };
    expect(deploymentProblems(older)).toEqual([]);
  });

  it("names every missing setting at once", () => {
    const problems = deploymentProblems({}).join("\n");
    for (const name of Object.keys(good)) expect(problems).toContain(name);
  });

  it.each([
    ["NEXT_PUBLIC_API_URL", "http://api.example.com"],
    ["NEXT_PUBLIC_API_URL", "api.example.com"],
    ["NEXT_PUBLIC_API_URL", "https://"],
    ["NEXT_PUBLIC_AUTH_ENABLED", "false"],
    ["NEXT_PUBLIC_AUTH_ENABLED", "True"], // the site itself only takes "true"
    ["NEXT_PUBLIC_SUPABASE_URL", "http://project.supabase.co"],
    ["NEXT_PUBLIC_SUPABASE_ANON_KEY", ""],
    ["NEXT_PUBLIC_SUPABASE_ANON_KEY", "sb_secret_example"],
    ["NEXT_PUBLIC_SUPABASE_ANON_KEY", jwtKey("service_role")],
  ])("refuses %s=%s without repeating a key", (name, value) => {
    const problems = deploymentProblems({ ...good, [name]: value });
    expect(problems).toHaveLength(1);
    expect(problems[0]).toContain(name);
    if (name.endsWith("KEY") && value) expect(problems[0]).not.toContain(value);
  });

  it.each([...Object.keys(good), "NEXT_PUBLIC_SENTRY_DSN"])(
    "says what to do when Vercel can't read %s",
    (name) => {
      const problems = deploymentProblems({ ...good, [name]: "[SENSITIVE]" });
      expect(problems).toHaveLength(1);
      expect(problems[0]).toMatch(new RegExp(`^${name} .*add it again as Config`));
    },
  );
});
