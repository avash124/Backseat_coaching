import type { Metadata } from "next";
import Link from "next/link";

import { CourtSetupLoader } from "./court-setup";

export const metadata: Metadata = { title: "Court setup" };

export default async function CourtSetupPage({
  params,
  searchParams,
}: {
  params: Promise<{ videoId: string }>;
  searchParams: Promise<{ t?: string | string[] }>;
}) {
  const { videoId } = await params;
  // ?t=93.5 opens the video at that moment, to mark one more picture there.
  const t = Number((await searchParams).t);
  return (
    // Wider than other pages: the bigger the picture, the easier it is to click the right spot.
    <div className="relative left-1/2 flex w-[min(100vw-2rem,84rem)] -translate-x-1/2 flex-col gap-6">
      <div className="flex flex-col gap-1">
        <Link
          href={`/videos/${videoId}`}
          className="self-start text-sm text-muted-foreground underline-offset-4 hover:underline"
        >
          Back to the game
        </Link>
        <h1 className="font-heading text-2xl font-semibold">Court setup</h1>
      </div>
      <CourtSetupLoader videoId={videoId} startAt={t > 0 ? t : null} />
    </div>
  );
}
