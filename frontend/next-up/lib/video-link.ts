/**
 * The game video plays from a link that stops working after an hour, and games run longer than
 * that. So when an expired link fails, the player gets a new one and carries on.
 */

const LINK_LIFETIME_MS = 3_600_000;
/** An expired link has worked for a while. One that fails sooner than this has another problem. */
const MIN_WORKING_MS = 60_000;

/**
 * Whether a new link could get a failed video going again. `givenAt` is when the player got the
 * current link, and `loadedAt` when that link first gave us the video, or null if it never did.
 * A link can expire unused: browsers load no video in a tab that nobody has looked at yet.
 *
 * A damaged or missing video fails again as soon as it has its new link, so it gets one at most.
 */
export function shouldRenewLink(givenAt: number, loadedAt: number | null, now: number): boolean {
  const worked = loadedAt !== null && now - loadedAt >= MIN_WORKING_MS;
  return worked || now - givenAt >= LINK_LIFETIME_MS;
}
