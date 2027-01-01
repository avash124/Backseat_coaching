"use client";

import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react";

import { useVideoLink } from "@/components/annotated-video";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import type { Size } from "@/lib/court-setup";

/** A frame of the video at full size. Kept, so that it stays when the video's link expires. */
export interface Picture {
  time: number;
  canvas: HTMLCanvasElement;
}

function copyFrame(video: HTMLVideoElement, time: number): Picture {
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d")?.drawImage(video, 0, 0);
  return { time, canvas };
}

const happens = (video: HTMLVideoElement, event: string) =>
  new Promise((resolve) => video.addEventListener(event, resolve, { once: true }));

/** After pausing, the last frame may still be on its way to the screen. */
const SETTLE_MS = 150;

/**
 * Takes pictures from the video: `take` the one on screen, and by itself the one at `wanted`, for
 * points that were marked on an earlier visit.
 */
export function usePictures(videoRef: RefObject<HTMLVideoElement | null>, wanted: number | null) {
  const [pictures, setPictures] = useState<Picture[]>([]);
  const at = (time: number) => pictures.find((p) => Math.abs(p.time - time) < 1e-3) ?? null;
  const missing = wanted !== null && !at(wanted) ? wanted : null;
  // The time of the frame on screen, where the browser reports it. On a paused video,
  // video.currentTime can be nearer to the next frame.
  const frameTime = useRef<number | null>(null);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || typeof video.requestVideoFrameCallback !== "function") return;
    const onFrame = (_now: number, metadata: VideoFrameCallbackMetadata) => {
      frameTime.current = metadata.mediaTime;
      handle = video.requestVideoFrameCallback(onFrame);
    };
    const forget = () => {
      frameTime.current = null;
    };
    let handle = video.requestVideoFrameCallback(onFrame);
    video.addEventListener("seeking", forget);
    return () => {
      video.cancelVideoFrameCallback(handle);
      video.removeEventListener("seeking", forget);
    };
  }, [videoRef]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || missing === null) return;
    // Just inside the frame: exactly at its start, rounding can give the one before.
    const target = () => Math.min(missing + 0.001, video.duration);
    const seek = () => {
      video.pause();
      video.currentTime = target();
    };
    const arrived = () => {
      // After a new link, the video first goes back to where the old one stopped.
      if (Math.abs(video.currentTime - target()) > 0.01) seek();
      else setPictures((all) => [...all, copyFrame(video, missing)]);
    };
    if (video.readyState >= video.HAVE_METADATA) seek();
    video.addEventListener("loadedmetadata", seek);
    video.addEventListener("seeked", arrived);
    return () => {
      video.removeEventListener("loadedmetadata", seek);
      video.removeEventListener("seeked", arrived);
    };
  }, [videoRef, missing]);

  const take = async (): Promise<number | null> => {
    const video = videoRef.current;
    if (!video) return null;
    video.pause();
    if (video.seeking) await happens(video, "seeked");
    else if (video.readyState < video.HAVE_CURRENT_DATA) await happens(video, "loadeddata");
    await new Promise((resolve) => setTimeout(resolve, SETTLE_MS));
    const time = frameTime.current ?? video.currentTime;
    if (!at(time)) setPictures((all) => [...all, copyFrame(video, time)]);
    return time;
  };

  return { at, take };
}

/**
 * The game video, for finding a picture in. `children`, when there are any, cover it: it stays
 * underneath because browsers don't decode a video that isn't on the page.
 */
export function VideoStage({
  src,
  renewSrc,
  videoRef,
  size,
  onSize,
  children,
}: {
  src: string;
  renewSrc: () => Promise<string | null>;
  videoRef: RefObject<HTMLVideoElement | null>;
  size: Size | null;
  onSize: (size: Size) => void;
  children?: ReactNode;
}) {
  const link = useVideoLink(videoRef, renewSrc);
  const { width, height } = size ?? { width: 16, height: 9 };

  return (
    <div className="flex flex-col gap-3">
      <div
        className="relative mx-auto w-full overflow-hidden rounded-xl bg-black"
        // All of it has to fit on the screen, whatever its shape.
        style={{ aspectRatio: `${width} / ${height}`, maxWidth: `${(75 * width) / height}vh` }}
      >
        <video
          ref={videoRef}
          src={src}
          aria-label="Game video"
          controls={!children}
          controlsList="nofullscreen"
          tabIndex={children ? -1 : undefined}
          aria-hidden={children ? true : undefined}
          playsInline
          muted
          preload="metadata"
          className="size-full object-contain [&::-webkit-media-controls-fullscreen-button]:hidden"
          onPlay={link.onPlay}
          onPause={link.onPause}
          onLoadStart={link.onLoadStart}
          onLoadedMetadata={({ currentTarget: video }) => {
            link.onLoadedMetadata();
            onSize({ width: video.videoWidth, height: video.videoHeight });
          }}
          onSeeked={link.onSeeked}
          onError={link.onError}
        >
          Your browser can&apos;t play this video.
        </video>
        {children}
        {link.renewing && !children && (
          <p
            role="status"
            className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 rounded-full bg-black/70 px-3 py-1 text-sm whitespace-nowrap text-white"
          >
            Reconnecting to the video…
          </p>
        )}
      </div>
      {link.problem && (
        <>
          <Alert variant="destructive">
            <AlertTitle>We can&apos;t play this video</AlertTitle>
            <AlertDescription>{link.problem}</AlertDescription>
          </Alert>
          <Button className="self-start" onClick={link.reload}>
            Reload video
          </Button>
        </>
      )}
    </div>
  );
}
