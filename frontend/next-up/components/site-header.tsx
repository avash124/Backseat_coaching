"use client";

import Link from "next/link";

import { useAuth } from "@/components/auth";
import { Button, buttonVariants } from "@/components/ui/button";
import { signOut } from "@/lib/supabase";
import { cn } from "@/lib/utils";

export function SiteHeader() {
  const { enabled, session } = useAuth();

  return (
    <header className="border-b">
      <div className="mx-auto flex h-14 w-full max-w-5xl items-center justify-between px-4">
        <div className="flex items-center gap-3">
          <Link href="/" className="font-heading text-lg font-semibold">
            Next-Up
          </Link>
          {(!enabled || session) && (
            <Link href="/videos" className={buttonVariants({ variant: "ghost" })}>
              My games
            </Link>
          )}
        </div>
        {enabled &&
          (session ? (
            <div className="flex items-center gap-3 text-sm">
              <span className="hidden text-muted-foreground sm:inline">{session.user.email}</span>
              <Button variant="outline" onClick={() => signOut(session)}>
                Sign out
              </Button>
            </div>
          ) : (
            <Link href="/login" className={cn(buttonVariants({ variant: "outline" }))}>
              Sign in
            </Link>
          ))}
      </div>
    </header>
  );
}
