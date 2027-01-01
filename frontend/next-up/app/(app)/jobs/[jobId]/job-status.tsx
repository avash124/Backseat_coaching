"use client";

import { useQuery } from "@tanstack/react-query";
import { Loader2 } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect } from "react";

import { TryAgain } from "@/components/try-again";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { buttonVariants } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { ApiError, api, errorMessage } from "@/lib/api";
import { cn } from "@/lib/utils";

const POLL_MS = 2000;

/** What happens to the game while it waits, and while it runs. */
const MESSAGES = {
  analysis: {
    queued: "Your game is in line to be analyzed. This page will update on its own.",
    processing: "Tracking the players in your game. This page will update on its own.",
  },
  court: {
    queued: "Your game is in line to be mapped onto the court. This page will update on its own.",
    processing: "Mapping the players onto your court. This page will update on its own.",
  },
};

export function JobStatus({ jobId }: { jobId: string }) {
  const router = useRouter();
  const job = useQuery({
    queryKey: ["job", jobId],
    queryFn: () => api.getJob(jobId),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (status === "done" || status === "failed") return false;
      // Keep polling through network blips and server errors, but not refusals.
      const error = query.state.error;
      if (error instanceof ApiError && error.status < 500) return false;
      return POLL_MS;
    },
  });

  const status = job.data?.status;
  const videoId = job.data?.video_id;
  useEffect(() => {
    if (status === "done" && videoId) router.replace(`/videos/${videoId}`);
  }, [status, videoId, router]);

  // An older API doesn't send the kind.
  const kind = job.data?.kind ?? "analysis";
  const heading = (
    <h1 className="font-heading text-2xl font-semibold">
      {kind === "court" ? "Court mapping" : "Game analysis"}
    </h1>
  );

  const refused = job.error instanceof ApiError && job.error.status < 500;
  if (job.isError && (refused || !job.data)) {
    return (
      <>
        {heading}
        <Alert variant="destructive">
          <AlertTitle>We couldn&apos;t check on this game</AlertTitle>
          <AlertDescription>{errorMessage(job.error)}</AlertDescription>
        </Alert>
      </>
    );
  }

  if (job.data?.status === "failed" && kind === "court") {
    return (
      <>
        {heading}
        <div className="flex flex-col gap-4">
          <Alert variant="destructive">
            <AlertTitle>We couldn&apos;t map this game onto the court</AlertTitle>
            <AlertDescription>
              {job.data.error || "Something went wrong while mapping. Your points are saved."}
            </AlertDescription>
          </Alert>
          <div className="flex flex-wrap gap-2">
            <Link href={`/videos/${videoId}/court`} className={buttonVariants()}>
              Open the court setup
            </Link>
            <Link
              href={`/videos/${videoId}`}
              className={cn(buttonVariants({ variant: "outline" }))}
            >
              Back to the game
            </Link>
          </div>
        </div>
      </>
    );
  }

  if (job.data?.status === "failed") {
    return (
      <>
        {heading}
        <div className="flex flex-col gap-4">
          <Alert variant="destructive">
            <AlertTitle>We couldn&apos;t analyze this game</AlertTitle>
            <AlertDescription>
              {job.data.error || "Something went wrong while analyzing the video."}
            </AlertDescription>
          </Alert>
          {job.data.can_retry ? (
            <TryAgain videoId={job.data.video_id} replace>
              <Link href="/upload" className={cn(buttonVariants({ variant: "outline" }))}>
                Upload a game
              </Link>
            </TryAgain>
          ) : (
            <div className="flex flex-wrap gap-2">
              <Link href="/upload" className={buttonVariants()}>
                Upload a game
              </Link>
              <Link href="/videos" className={cn(buttonVariants({ variant: "outline" }))}>
                My games
              </Link>
            </div>
          )}
        </div>
      </>
    );
  }

  const message =
    status === "done"
      ? "All done. Opening your results…"
      : MESSAGES[kind][status === "processing" ? "processing" : "queued"];

  return (
    <>
      {heading}
      <Card>
        <CardContent className="flex items-center gap-3">
          <Loader2 className="size-5 shrink-0 animate-spin text-muted-foreground" />
          <p>{job.isPending ? "Checking on your game…" : message}</p>
        </CardContent>
      </Card>
    </>
  );
}
