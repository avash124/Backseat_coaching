import type { Metadata } from "next";

import { JobStatus } from "./job-status";

export const metadata: Metadata = { title: "Game analysis" };

export default async function JobPage({ params }: { params: Promise<{ jobId: string }> }) {
  const { jobId } = await params;
  return (
    <div className="mx-auto flex max-w-2xl flex-col gap-6">
      <JobStatus jobId={jobId} />
    </div>
  );
}
