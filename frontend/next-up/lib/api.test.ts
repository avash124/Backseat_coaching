import { AuthRetryableFetchError, type Session } from "@supabase/supabase-js";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  ApiError,
  api,
  courtErrorMessage,
  errorMessage,
  reprocessErrorMessage,
  uploadErrorMessage,
} from "@/lib/api";
import { getSession } from "@/lib/supabase";

vi.mock("@/lib/supabase", () => ({ getSession: vi.fn(async () => null) }));

function respond(status: number, body?: unknown) {
  const fetchMock = vi.fn<(url: string, init?: RequestInit) => Promise<Response>>(async () =>
    new Response(body === undefined ? null : JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json" },
    }),
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("api requests", () => {
  it("sends JSON to the API and no token when signed out", async () => {
    const fetchMock = respond(200, { video_id: "v", storage_key: "k", part_size: 10, part_count: 1 });

    await api.createUpload({ filename: "g.mp4", content_type: "video/mp4", size_bytes: 10 });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("http://localhost:8000/uploads");
    expect(init?.method).toBe("POST");
    expect(JSON.parse(init?.body as string)).toEqual({
      filename: "g.mp4",
      content_type: "video/mp4",
      size_bytes: 10,
    });
    expect(init?.headers).toEqual({ "Content-Type": "application/json" });
  });

  it("attaches the access token when there is one", async () => {
    vi.mocked(getSession).mockResolvedValueOnce({ access_token: "token-123" } as Session);
    const fetchMock = respond(200, { id: "j", video_id: "v", status: "queued", pipeline_version: "0", error: null, can_retry: false });

    await api.getJob("j");

    expect(fetchMock.mock.calls[0][1]?.headers).toEqual({ Authorization: "Bearer token-123" });
  });

  it("handles an empty 204 response", async () => {
    respond(204);
    await expect(api.cancelUpload("v")).resolves.toBeUndefined();
  });

  it("turns error responses into ApiError with the server's detail", async () => {
    respond(413, { detail: "File exceeds 8 GB" });
    const error = await api.createUpload({ filename: "g.mp4", content_type: "video/mp4", size_bytes: 1 }).catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 413, message: "File exceeds 8 GB" });
  });

  it("copes with validation errors whose detail is a list", async () => {
    respond(422, { detail: [{ loc: ["body"], msg: "field required" }] });
    const error = await api.confirmUpload("v").catch((e) => e);
    expect(error).toMatchObject({ status: 422, message: "Request failed (422)" });
  });
});

describe("games", () => {
  it("lists the coach's games", async () => {
    const videos = [
      {
        id: "v",
        filename: "game.mp4",
        status: "processing",
        created_at: "2026-12-22T15:30:00Z",
        duration_s: null,
        job_id: "j",
        can_retry: false,
      },
    ];
    const fetchMock = respond(200, { videos });

    await expect(api.listVideos()).resolves.toEqual({ videos });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("http://localhost:8000/videos");
    expect(init?.method).toBe("GET");
  });

  it("deletes a game", async () => {
    const fetchMock = respond(204);

    await expect(api.deleteVideo("v")).resolves.toBeUndefined();

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("http://localhost:8000/videos/v");
    expect(init?.method).toBe("DELETE");
  });

  it("analyzes a game again without sending a body", async () => {
    const fetchMock = respond(200, { job_id: "j2" });

    await expect(api.reprocessVideo("v")).resolves.toEqual({ job_id: "j2" });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("http://localhost:8000/videos/v/reprocess");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBeUndefined();
  });
});

describe("court requests", () => {
  const base = "http://localhost:8000";

  it("sends the clicks to be checked", async () => {
    const fetchMock = respond(202, { id: "c", status: "checking" });
    const body = {
      level: "hs" as const,
      length_ft: null,
      image_size: [1920, 1080] as [number, number],
      keyframes: [{ timestamp_s: 10, landmarks: { center: [5, 6] as [number, number] } }],
      saved_court_id: null,
    };

    await api.checkCourt("v", body);

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe(`${base}/videos/v/court/calibrations`);
    expect(init?.method).toBe("POST");
    expect(JSON.parse(init?.body as string)).toEqual(body);
  });

  it("maps the game with a checked court, and names it only if asked to", async () => {
    const fetchMock = respond(200, { job_id: "j" });

    await expect(api.applyCalibration("v", "c", "Home gym")).resolves.toEqual({ job_id: "j" });
    await api.applyCalibration("v", "c", null);

    const bodies = fetchMock.mock.calls.map(([, init]) => JSON.parse(init?.body as string));
    expect(fetchMock.mock.calls[0][0]).toBe(`${base}/videos/v/court/calibrations/c/apply`);
    expect(bodies).toEqual([{ save_as: "Home gym" }, { save_as: null }]);
  });

  it("deletes a saved court", async () => {
    const fetchMock = respond(204);
    await expect(api.deleteSavedCourt("s")).resolves.toBeUndefined();
    expect(fetchMock.mock.calls[0][0]).toBe(`${base}/courts/s`);
    expect(fetchMock.mock.calls[0][1]?.method).toBe("DELETE");
  });
});

describe("courtErrorMessage", () => {
  it.each([
    [409, "isn't possible right now"],
    [422, "Check the length"],
    [404, "couldn't find that game"],
    [500, "on our end"],
  ])("explains a %i in plain language", (status, text) => {
    expect(courtErrorMessage(new ApiError(status, "detail"))).toContain(text);
  });

  it("explains a network failure", () => {
    expect(courtErrorMessage(new TypeError("Failed to fetch"))).toContain("internet connection");
  });
});

describe("reprocessErrorMessage", () => {
  it("explains why a game can't be analyzed again", () => {
    const text = reprocessErrorMessage(new ApiError(409, "Video is still processing"));
    expect(text).toContain("being analyzed already");
    expect(text).toContain("uploaded again");
  });

  it.each([
    [404, "couldn't find that game"],
    [500, "on our end"],
  ])("falls back to the general message for a %i", (status, text) => {
    expect(reprocessErrorMessage(new ApiError(status, "detail"))).toContain(text);
  });
});

describe("uploadErrorMessage", () => {
  it.each([
    [413, "too large"],
    [415, "MP4 or MOV"],
    [422, "playable video"],
    [409, "Try again"],
    [401, "on our end"], // the session has been renewed by then
    [500, "on our end"],
  ])("explains a %i in plain language", (status, text) => {
    expect(uploadErrorMessage(new ApiError(status, "detail"))).toContain(text);
  });

  it("explains a network failure", () => {
    expect(uploadErrorMessage(new Error("Network error during upload"))).toContain("internet connection");
  });
});

describe("errorMessage", () => {
  it.each([
    [404, "couldn't find that game"],
    [422, "couldn't find that game"],
    [401, "on our end"], // the session has been renewed by then
    [503, "on our end"],
  ])("explains a %i when loading a game", (status, text) => {
    expect(errorMessage(new ApiError(status, "detail"))).toContain(text);
  });

  it("explains a network failure", () => {
    expect(errorMessage(new TypeError("Failed to fetch"))).toContain("internet connection");
  });

  it("doesn't blame the coach's connection when it is Supabase that is away", () => {
    const outage = new AuthRetryableFetchError("Service Unavailable", 503);
    expect(errorMessage(outage)).toContain("sign-in service isn't working");
  });
});
