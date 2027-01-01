import type { VideoResults } from "@/lib/api";

/**
 * What the results page shows once the game it has open is finished: everything new, but the video
 * link it already plays. Every answer has another link, and a new one would start the video over.
 */
export function finishedResults(shown: VideoResults | undefined, now: VideoResults): VideoResults {
  return { ...now, video_url: shown?.video_url ?? now.video_url };
}
