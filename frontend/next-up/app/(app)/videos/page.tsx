import type { Metadata } from "next";
import Link from "next/link";

import { buttonVariants } from "@/components/ui/button";

import { Games } from "./games";

export const metadata: Metadata = { title: "My games" };

export default function GamesPage() {
  return (
    <div className="flex flex-col gap-6">
      <div className="flex items-center justify-between gap-4">
        <h1 className="font-heading text-2xl font-semibold">My games</h1>
        <Link href="/upload" className={buttonVariants()}>
          Upload a game
        </Link>
      </div>
      <Games />
    </div>
  );
}
