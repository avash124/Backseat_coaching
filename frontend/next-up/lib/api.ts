import { isAuthRetryableFetchError, type Session } from "@supabase/supabase-js";

import { API_URL, AUTH_ENABLED } from "@/lib/config";
import { signInErrorMessage } from "@/lib/sign-in";
import { getSession, renewSession } from "@/lib/supabase";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    detail: string | null,
  ) {
    super(detail ?? `Request failed (${status})`);
    this.name = "ApiError";
  }
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const send = (session: Session | null) => {
    const headers: Record<string, string> = {};
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (session) headers["Authorization"] = `Bearer ${session.access_token}`;
    return fetch(`${API_URL}${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  };

  const session = await getSession();
  let response = await send(session);
  if (response.status === 401 && AUTH_ENABLED) {
    const renewed = await renewSession();
    // By now somebody else may have signed in here, and this request isn't theirs.
    if (renewed && renewed.user.id === session?.user.id) response = await send(renewed);
  }

  if (!response.ok) {
    // FastAPI sends {"detail": "..."}; for request-validation errors detail is
    // a list, which is no use as a message.
    const payload = await response.json().catch(() => null);
    const detail = typeof payload?.detail === "string" ? payload.detail : null;
    throw new ApiError(response.status, detail);
  }
  if (response.status === 204) return undefined as T;
  return response.json();
}

export interface UploadSession {
  video_id: string;
  storage_key: string;
  part_size: number;
  part_count: number;
}

export interface UploadedPart {
  part_number: number;
  size_bytes: number;
}

export interface UploadStatus {
  part_size: number;
  part_count: number;
  uploaded: UploadedPart[];
}

export interface PartUrl {
  part_number: number;
  url: string;
}

export type JobStatus = "queued" | "processing" | "done" | "failed";

export interface Job {
  id: string;
  video_id: string;
  status: JobStatus;
  /** Null until the job has succeeded. */
  pipeline_version: string | null;
  /** Why it failed, written for a coach. */
  error: string | null;
  /** It failed, but analyzing the same video again could work. */
  can_retry: boolean;
}

export type VideoStatus = "uploading" | "processing" | "done" | "failed";

export interface Video {
  id: string;
  filename: string;
  status: VideoStatus;
  /** When the upload started, as an ISO timestamp. */
  created_at: string;
  /** Null until an analysis has measured it. */
  duration_s: number | null;
  /** The newest job; null while the upload isn't finished. */
  job_id: string | null;
  /** That job failed, but analyzing the same video again could work. */
  can_retry: boolean;
}

export interface Play {
  start_s: number;
  end_s: number;
  team: number | null;
  play_type: string | null;
  outcome: string | null;
  confidence: number | null;
}

export interface VideoResults {
  video_id: string;
  status: VideoStatus;
  /** Presigned: stops working an hour after it was issued (see lib/video-link.ts). */
  video_url: string | null;
  /** Presigned link to the overlay-1 tracking file (see lib/overlay.ts); null until tracking exists. */
  overlay_url: string | null;
  plays: Play[];
}

export const api = {
  createUpload: (file: { filename: string; content_type: string; size_bytes: number }) =>
    request<UploadSession>("POST", "/uploads", file),
  getUploadStatus: (videoId: string) =>
    request<UploadStatus>("GET", `/uploads/${videoId}/parts`),
  getPartUrls: (videoId: string, partNumbers: number[]) =>
    request<{ parts: PartUrl[] }>("POST", `/uploads/${videoId}/parts`, {
      part_numbers: partNumbers,
    }),
  confirmUpload: (videoId: string) =>
    request<{ job_id: string }>("POST", `/uploads/${videoId}/confirm`),
  cancelUpload: (videoId: string) => request<void>("DELETE", `/uploads/${videoId}`),
  getJob: (jobId: string) => request<Job>("GET", `/jobs/${jobId}`),
  /** The coach's games, newest first. */
  listVideos: () => request<{ videos: Video[] }>("GET", "/videos"),
  getResults: (videoId: string) =>
    request<VideoResults>("GET", `/videos/${videoId}/results`),
  /** Analyze the stored video again. */
  reprocessVideo: (videoId: string) =>
    request<{ job_id: string }>("POST", `/videos/${videoId}/reprocess`),
  /** Delete a game and everything made from it. */
  deleteVideo: (videoId: string) => request<void>("DELETE", `/videos/${videoId}`),
};

/** A plain-language message for anything thrown while loading a game or job. */
export function errorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    switch (error.status) {
      case 404:
      case 422: // a malformed id in the address
        return "We couldn't find that game. It may have been removed, or it belongs to a different account.";
    }
    // Also for a 401: the session has just been renewed, so signing in again wouldn't help.
    return "Something went wrong on our end. Please try again in a moment.";
  }
  if (isAuthRetryableFetchError(error)) return signInErrorMessage(error);
  return "We couldn't reach the server. Check your internet connection and try again.";
}

/** Like errorMessage, plus the reasons the server can refuse an upload. */
export function uploadErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    switch (error.status) {
      case 409:
        return "Part of the video didn't arrive. Click Try again to send the missing pieces.";
      case 413:
        return "This video is too large to upload. Try a shorter or lower-quality recording.";
      case 415:
        return "That file type isn't supported. Please choose an MP4 or MOV video.";
      case 422:
        return "This file doesn't look like a playable video. Please export it again as MP4 or MOV and retry.";
    }
  }
  return errorMessage(error);
}

/** Like errorMessage, plus the reasons the server can refuse to analyze a game again. */
export function reprocessErrorMessage(error: unknown): string {
  if (error instanceof ApiError && error.status === 409) {
    return "This game can't be analyzed again right now. It's either being analyzed already, or its video is no longer stored and needs to be uploaded again.";
  }
  return errorMessage(error);
}
