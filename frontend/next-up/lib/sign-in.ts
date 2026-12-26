import { isAuthError, isAuthRetryableFetchError } from "@supabase/supabase-js";

/**
 * Why somebody couldn't sign in or create an account, in plain words. The codes are those of
 * @supabase/auth-js. No message may tell a stranger whether an email address has an account.
 */
export function signInErrorMessage(error: unknown): string {
  if (isAuthRetryableFetchError(error)) {
    return error.status
      ? "The sign-in service isn't working right now. Please try again in a few minutes."
      : "We couldn't reach the sign-in service. Check your internet connection and try again.";
  }
  if (isAuthError(error)) {
    if (error.status === 429) return "Too many tries. Please wait a few minutes and try again.";
    switch (error.code) {
      case "invalid_credentials":
      case "user_banned": // said before the password is checked, so it would give the address away
        return "That email address and password don't match. Please check both and try again.";
      case "email_not_confirmed": // only said once the password was right
        return "Your email address isn't confirmed yet. Click the link in the email we sent you, or ask the person who runs this site to confirm it.";
      case "signup_disabled":
        return "This site is by invitation only. Ask the person who runs it to add you. If they already have, sign in instead.";
      case "weak_password":
        return "That password is too easy to guess. Choose a longer one, with letters, numbers and symbols.";
    }
  }
  return "That didn't work. Check your email address and password, and try again. If it keeps happening, tell the person who runs this site.";
}

/**
 * Where to go after signing in. Anybody can put anything into a link to the sign-in page, so only
 * plain addresses like the app's own count, and none that a browser could read as another site.
 */
export function returnPath(next: string | null): string {
  return next && /^(\/[\w-]+)+$/.test(next) ? next : "/upload";
}
