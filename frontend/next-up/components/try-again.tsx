"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import type { ReactNode } from "react";

import { Button } from "@/components/ui/button";
import { api, reprocessErrorMessage } from "@/lib/api";

/**
 * Analyzes a stored game again, with nothing to upload, and opens the new job's page. `children`
 * are other choices to show beside the button. Has no wrapper, so that in a row the error can have
 * a line to itself.
 */
export function TryAgain({
  videoId,
  replace = false,
  children,
}: {
  videoId: string;
  /** Leave the current page out of the browser's history, so Back doesn't return to an old failure. */
  replace?: boolean;
  children?: ReactNode;
}) {
  const router = useRouter();
  const queryClient = useQueryClient();
  const retry = useMutation({
    mutationFn: () => api.reprocessVideo(videoId),
    networkMode: "always", // when offline, say so instead of waiting for a connection
    onSettled: () => {
      // The coach may have gone to "My games" meanwhile, where the game is still shown as failed.
      // After an error too: it may be running or gone already, because of another tab.
      queryClient.invalidateQueries({ queryKey: ["videos"] });
    },
  });
  // Opens the job from here because an onSuccess given to mutate() is skipped once the coach has
  // left the page. One given to useMutation isn't, and would pull them away from what they do now.
  const start = () =>
    retry.mutate(undefined, {
      onSuccess: ({ job_id }) => router[replace ? "replace" : "push"](`/jobs/${job_id}`),
    });
  const starting = retry.isPending || retry.isSuccess;

  return (
    <>
      <div className="flex flex-wrap gap-2">
        <Button
          onClick={start}
          disabled={starting}
          focusableWhenDisabled
          className="data-disabled:opacity-50"
        >
          {starting ? "Starting…" : "Try again"}
        </Button>
        {children}
      </div>
      {retry.isError && (
        <p role="alert" className="w-full text-sm text-destructive">
          {reprocessErrorMessage(retry.error)}
        </p>
      )}
    </>
  );
}
