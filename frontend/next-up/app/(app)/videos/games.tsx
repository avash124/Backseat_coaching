"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader2 } from "lucide-react";
import Link from "next/link";
import { useRef, type RefObject } from "react";

import { TryAgain } from "@/components/try-again";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import {
  AlertDialog,
  AlertDialogClose,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Button, buttonVariants } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { api, errorMessage, type Video } from "@/lib/api";
import { formatDate, formatDuration } from "@/lib/format";
import { DELETE_WARNING, STATUS_TEXT, runningJobs } from "@/lib/games";
import { cn } from "@/lib/utils";

const REFRESH_MS = 10_000;

export function Games() {
  const list = useRef<HTMLDivElement>(null);
  const games = useQuery({
    queryKey: ["videos"],
    queryFn: async ({ client }) => {
      // The server may only find out that a job has finished when it's asked about that job.
      const last = client.getQueryData<Video[]>(["videos"]) ?? [];
      await Promise.allSettled(runningJobs(last).map((id) => api.getJob(id)));
      return (await api.listVideos()).videos;
    },
    refetchInterval: ({ state }) => (runningJobs(state.data ?? []).length > 0 ? REFRESH_MS : false),
  });

  if (games.isPending) return <p className="text-muted-foreground">Loading your games…</p>;

  return (
    <div ref={list} tabIndex={-1} className="flex flex-col gap-4 outline-none">
      {games.isError && (
        <>
          <Alert variant="destructive">
            <AlertTitle>
              {games.data ? "This list may be out of date" : "We couldn't load your games"}
            </AlertTitle>
            <AlertDescription>{errorMessage(games.error)}</AlertDescription>
          </Alert>
          <Button className="self-start" onClick={() => games.refetch()}>
            {games.isFetching ? "Trying…" : "Try again"}
          </Button>
        </>
      )}
      {games.data?.length === 0 && (
        <p className="text-muted-foreground">
          You haven&apos;t uploaded a game yet. When you do, it will be listed here.
        </p>
      )}
      {games.data && games.data.length > 0 && (
        <Card className="py-0">
          <ul className="divide-y">
            {games.data.map((game) => (
              <GameRow key={game.id} game={game} list={list} />
            ))}
          </ul>
        </Card>
      )}
    </div>
  );
}

interface GameProps {
  game: Video;
  /** Gets the focus when a game is deleted, as the button that had it is gone too. */
  list: RefObject<HTMLElement | null>;
}

function GameRow({ game, list }: GameProps) {
  const { id, filename, status, created_at, duration_s, job_id, can_retry } = game;

  return (
    <li className="flex flex-col gap-x-6 gap-y-3 p-4 sm:flex-row sm:flex-wrap sm:items-center">
      <div className="flex min-w-0 flex-col gap-1 sm:flex-1">
        <p className="text-base font-medium wrap-anywhere">{filename}</p>
        <p className="text-muted-foreground">
          {status === "uploading" ? "Started" : "Uploaded"} {formatDate(created_at)}
          {duration_s !== null && ` · ${formatDuration(duration_s)}`}
        </p>
        <p className={cn("flex items-center gap-1.5", status === "failed" && "text-destructive")}>
          {status === "processing" && (
            <Loader2 className="size-4 shrink-0 animate-spin" aria-hidden="true" />
          )}
          {STATUS_TEXT[status]}
        </p>
        {status === "uploading" && (
          <p className="text-muted-foreground">
            To continue, choose the same file on the upload page, in the browser you started with.
          </p>
        )}
      </div>
      {status === "failed" && can_retry ? (
        <TryAgain videoId={id}>
          <DeleteGame game={game} list={list} />
        </TryAgain>
      ) : (
        <div className="flex gap-2">
          {/* With prefetch, these pages open at once. Without it, Next waits for its server first. */}
          {status === "done" && (
            <Link href={`/videos/${id}`} prefetch className={buttonVariants()}>
              Watch
            </Link>
          )}
          {status === "done" && (
            <Link
              href={`/videos/${id}/court`}
              prefetch
              aria-label={`Court setup for ${filename}`}
              className={cn(buttonVariants({ variant: "outline" }))}
            >
              Court setup
            </Link>
          )}
          {status === "processing" && (
            <Link
              href={`/jobs/${job_id}`}
              prefetch
              className={cn(buttonVariants({ variant: "outline" }))}
            >
              See progress
            </Link>
          )}
          {status === "failed" && (
            <Link
              href={`/jobs/${job_id}`}
              prefetch
              className={cn(buttonVariants({ variant: "outline" }))}
            >
              See why
            </Link>
          )}
          {status === "uploading" && (
            <Link href="/upload" className={cn(buttonVariants({ variant: "outline" }))}>
              Continue upload
            </Link>
          )}
          <DeleteGame game={game} list={list} />
        </div>
      )}
    </li>
  );
}

function DeleteGame({ game, list }: GameProps) {
  const queryClient = useQueryClient();
  const remove = useMutation({
    mutationFn: () => api.deleteVideo(game.id),
    networkMode: "always", // when offline, fail now instead of deleting it later
    onSuccess: () => {
      // Takes the game's row off the page, and this dialog with it.
      queryClient.setQueryData<Video[]>(["videos"], (games) =>
        games?.filter(({ id }) => id !== game.id),
      );
    },
    onSettled: () => {
      // After an error too: the game may be gone already, deleted in another tab. Not returned,
      // because then an error would only show once the new list was here.
      queryClient.invalidateQueries({ queryKey: ["videos"] });
    },
  });

  return (
    <AlertDialog
      onOpenChange={(open, details) => {
        if (remove.isPending) details.cancel(); // stay open until the server has answered
        else if (open) remove.reset(); // forget an error from an earlier try
      }}
    >
      <AlertDialogTrigger
        render={<Button variant="outline" aria-label={`Delete ${game.filename}`} />}
      >
        Delete
      </AlertDialogTrigger>
      <AlertDialogContent
        finalFocus={() => {
          if (!remove.isPending) return true;
          // It closes while the delete runs because the game is gone. Base UI would focus the first
          // button in the list instead of the list, and that can be another game's "Try again".
          list.current?.focus({ preventScroll: true });
          return false;
        }}
      >
        <AlertDialogTitle className="wrap-anywhere">
          Delete &ldquo;{game.filename}&rdquo;?
        </AlertDialogTitle>
        <AlertDialogDescription>{DELETE_WARNING[game.status]}</AlertDialogDescription>
        {remove.isError && (
          <p role="alert" className="text-destructive">
            {errorMessage(remove.error)}
          </p>
        )}
        <div className="flex justify-end gap-2">
          <AlertDialogClose disabled={remove.isPending} render={<Button variant="outline" />}>
            Keep game
          </AlertDialogClose>
          <Button
            variant="destructive"
            onClick={() => remove.mutate()}
            disabled={remove.isPending}
            focusableWhenDisabled
            className="data-disabled:opacity-50"
          >
            {remove.isPending ? "Deleting…" : "Delete game"}
          </Button>
        </div>
      </AlertDialogContent>
    </AlertDialog>
  );
}
