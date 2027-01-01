"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useRef, useState } from "react";

import { AnnotatedVideo } from "@/components/annotated-video";
import { TryAgain } from "@/components/try-again";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button, buttonVariants } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ApiError, api, errorMessage, type VideoResults } from "@/lib/api";
import { formatTime, humanize } from "@/lib/format";
import { finishedResults } from "@/lib/results";
import { cn } from "@/lib/utils";

/** How often to ask whether a game that is still being worked on is finished. */
const POLL_MS = 10_000;

export function Results({ videoId }: { videoId: string }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const queryClient = useQueryClient();
  const queryKey = ["results", videoId];
  const results = useQuery({
    queryKey,
    queryFn: () => api.getResults(videoId),
    // A refetch could hand back a new video link and restart playback.
    staleTime: Infinity,
    refetchOnWindowFocus: false,
    // But every visit asks again: the links expire, and a new analysis changes the results.
    gcTime: 0,
  });
  useQuery({
    queryKey: [...queryKey, "progress"],
    queryFn: async () => {
      const now = await api.getResults(videoId);
      if (now.status !== "processing") {
        queryClient.setQueryData<VideoResults>(queryKey, (shown) => finishedResults(shown, now));
      }
      return now.status;
    },
    enabled: results.data?.status === "processing",
    refetchInterval: POLL_MS,
    gcTime: 0,
  });

  if (results.isPending) return <p className="text-muted-foreground">Loading your game…</p>;
  if (results.isError) {
    const missing =
      results.error instanceof ApiError && [404, 422].includes(results.error.status);
    return (
      <div className="flex flex-col gap-4">
        <Alert variant="destructive">
          <AlertTitle>We couldn&apos;t load this game</AlertTitle>
          <AlertDescription>{errorMessage(results.error)}</AlertDescription>
        </Alert>
        {!missing && (
          <Button className="self-start" onClick={() => results.refetch()}>
            Try again
          </Button>
        )}
      </div>
    );
  }

  // An older API may not send the overlay and the court at all.
  const { video_url, overlay_url = null, topdown_url = null, plays, status } = results.data;
  const analyzing = status === "processing";

  const jumpTo = (index: number) => {
    setSelected(index);
    const video = videoRef.current;
    if (!video) return;
    video.currentTime = plays[index].start_s;
    video.play().catch(() => {}); // the coach can still press play
  };

  return (
    <div className="grid gap-6 lg:grid-cols-[2fr_1fr]">
      {status === "failed" && (
        <div className="flex flex-col gap-4 lg:col-span-2">
          <Alert variant="destructive">
            <AlertTitle>We couldn&apos;t analyze this game</AlertTitle>
            <AlertDescription>
              Your video is saved, so you can try again without uploading it a second time.
            </AlertDescription>
          </Alert>
          <TryAgain videoId={videoId} replace />
        </div>
      )}
      <div className="flex flex-col gap-3">
        {video_url ? (
          <AnnotatedVideo
            videoId={videoId}
            src={video_url}
            renewSrc={async () => (await api.getResults(videoId)).video_url}
            overlayUrl={overlay_url}
            topdownUrl={topdown_url}
            videoRef={videoRef}
            analyzing={analyzing}
          />
        ) : (
          <div className="flex aspect-video w-full items-center justify-center rounded-xl bg-muted p-6 text-center text-muted-foreground">
            The video isn&apos;t available to play right now.
          </div>
        )}
        {video_url && !topdown_url && status === "done" && (
          <div className="flex flex-col items-start gap-3 rounded-xl border border-dashed p-4">
            <div className="flex flex-col gap-1">
              <h2 className="font-medium">See this game from above</h2>
              <p className="text-sm text-muted-foreground">
                Mark a few spots of the court in the video, and everybody on the floor shows up as a
                dot on a diagram that moves with the film.
              </p>
            </div>
            <Link href={`/videos/${videoId}/court`} className={buttonVariants()}>
              Set up the court
            </Link>
          </div>
        )}
        {analyzing && (
          <p className="text-sm text-muted-foreground">
            We&apos;re still working on this game. What&apos;s new will show up here by itself.
          </p>
        )}
      </div>

      <Card size="sm">
        <CardHeader>
          <CardTitle>{plays.length === 0 ? "Plays" : `Plays (${plays.length})`}</CardTitle>
        </CardHeader>
        <CardContent>
          {plays.length === 0 ? (
            <p className="text-muted-foreground">
              Play detection is coming in a later update.
              {overlay_url && " For now you can watch the game with each player tracked on the video."}
            </p>
          ) : (
            <ol className="flex flex-col gap-1">
              {plays.map((play, index) => (
                <li key={`${play.start_s}-${index}`}>
                  <button
                    type="button"
                    onClick={() => jumpTo(index)}
                    className={cn(
                      "flex w-full flex-col gap-1 rounded-lg px-3 py-2 text-left transition-colors outline-none hover:bg-muted focus-visible:ring-3 focus-visible:ring-ring/50",
                      selected === index && "bg-muted",
                    )}
                  >
                    <span className="flex items-baseline justify-between gap-2">
                      <span className="font-medium">
                        {play.play_type ? humanize(play.play_type) : "Play"}
                      </span>
                      <span className="text-sm text-muted-foreground tabular-nums">
                        {formatTime(play.start_s)} – {formatTime(play.end_s)}
                      </span>
                    </span>
                    <span className="flex flex-wrap gap-x-3 text-sm text-muted-foreground">
                      <span>{play.team === null ? "Team unknown" : `Team ${play.team}`}</span>
                      {play.outcome && <span>{humanize(play.outcome)}</span>}
                      {play.confidence !== null && (
                        <span>{Math.round(play.confidence * 100)}% sure</span>
                      )}
                    </span>
                  </button>
                </li>
              ))}
            </ol>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
