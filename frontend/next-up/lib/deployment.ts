// Supabase shows its keys next to each other. A secret one opens the whole database, and
// anybody can read a NEXT_PUBLIC_ value in the site's code.
function isSecretKey(key: string): boolean {
  const claims = Buffer.from(key.split(".")[1] ?? "", "base64url").toString();
  return key.startsWith("sb_secret_") || claims.includes('"service_role"');
}

/** What is wrong with the settings of a site that goes live. Never repeats a value. */
export function deploymentProblems(env: Record<string, string | undefined>): string[] {
  const isHttps = (value = "") => /^https:\/\/\w/.test(value);
  const key = env.NEXT_PUBLIC_SUPABASE_ANON_KEY;

  // `vercel pull` writes this instead of a value that it isn't allowed to read.
  const unreadable = Object.keys(env).filter(
    (name) => name.startsWith("NEXT_PUBLIC_") && env[name] === "[SENSITIVE]",
  );
  const problems = unreadable.map(
    (name) =>
      `${name} is stored as a Secret ("sensitive") on Vercel, where the build can't read it: ` +
      "delete it there and add it again as Config, because its value is public anyway",
  );
  const refuse = (name: string, reason: string) => {
    if (!unreadable.includes(name)) problems.push(`${name} ${reason}`);
  };

  if (!isHttps(env.NEXT_PUBLIC_API_URL)) {
    refuse("NEXT_PUBLIC_API_URL", "must be the API's address and start with https://");
  }
  if (env.NEXT_PUBLIC_AUTH_ENABLED !== "true") {
    refuse("NEXT_PUBLIC_AUTH_ENABLED", 'must be "true", or nobody has to sign in');
  }
  if (!isHttps(env.NEXT_PUBLIC_SUPABASE_URL)) {
    refuse(
      "NEXT_PUBLIC_SUPABASE_URL",
      "must be the Supabase project's address and start with https://",
    );
  }
  if (!key) {
    refuse("NEXT_PUBLIC_SUPABASE_ANON_KEY", "must be the Supabase project's publishable key");
  } else if (isSecretKey(key)) {
    refuse(
      "NEXT_PUBLIC_SUPABASE_ANON_KEY",
      "is a secret key, and this would publish it: use the publishable key, and replace the " +
        "secret one in Supabase if it was ever deployed",
    );
  }
  return problems;
}
