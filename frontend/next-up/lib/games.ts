import type { Video, VideoStatus } from "@/lib/api";

/** Where a game stands, in a coach's words. */
export const STATUS_TEXT: Record<VideoStatus, string> = {
  uploading: "Upload not finished",
  processing: "Being analyzed",
  done: "Ready to watch",
  failed: "Couldn't be analyzed",
};

/** What a coach loses by deleting a game, for the confirmation. */
export const DELETE_WARNING: Record<VideoStatus, string> = {
  uploading:
    "What you've uploaded so far will be deleted, and you'd have to start the upload over. This can't be undone.",
  processing:
    "The analysis will stop, and the video and any player tracking will be deleted. This can't be undone.",
  done: "The video and its player tracking will be deleted. This can't be undone.",
  failed:
    "The video will be deleted, and you'd have to upload it again to analyze it. This can't be undone.",
};

/** The jobs of the games that are being analyzed. */
export function runningJobs(videos: Video[]): string[] {
  return videos.flatMap(({ status, job_id }) =>
    status === "processing" && job_id ? [job_id] : [],
  );
}
