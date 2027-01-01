"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, Loader2, Plus, Undo2 } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useReducer, useRef, useState, type ReactNode } from "react";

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
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import {
  ApiError,
  api,
  courtErrorMessage,
  errorMessage,
  type CourtCalibration,
  type CourtLevel,
  type CourtRequest,
  type CourtSetup as Setup,
  type SavedCourt,
} from "@/lib/api";
import { LEVELS, courtSpec, landmarkLabel } from "@/lib/court";
import {
  LENGTH_FT,
  MAX_SHOTS,
  MIN_POINTS_MORE,
  arrowStep,
  changeMarks,
  courtRequest,
  draftKey,
  driftedGaps,
  flaggedPoints,
  formatFeet,
  landmarkHint,
  lengthNote,
  levelWord,
  lostNote,
  mappedNote,
  mixedUp,
  parseLength,
  problemMessages,
  shotsFrom,
  startMarks,
  stepOf,
  whatIsMissing,
  type Draft,
  type Part,
  type Size,
} from "@/lib/court-setup";
import { formatTime } from "@/lib/format";

import { LandmarkDiagram, LandmarkSelect, MarkedPoints } from "./landmark-picker";
import { PictureView } from "./picture-view";
import { VideoStage, usePictures } from "./video-stage";

const POLL_MS = 2000;

export function CourtSetupLoader({
  videoId,
  startAt,
}: {
  videoId: string;
  startAt: number | null;
}) {
  const setup = useQuery({
    queryKey: ["court", videoId],
    queryFn: () => api.getCourt(videoId),
    // The page works on its own copy from here on, and every visit asks again.
    staleTime: Infinity,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
    gcTime: 0,
  });

  if (setup.isPending) return <p className="text-muted-foreground">Loading your game…</p>;
  if (setup.isError) {
    const missing = setup.error instanceof ApiError && [404, 422].includes(setup.error.status);
    return (
      <div className="flex flex-col gap-4">
        <Alert variant="destructive">
          <AlertTitle>We couldn&apos;t load this game</AlertTitle>
          <AlertDescription>{errorMessage(setup.error)}</AlertDescription>
        </Alert>
        {!missing && (
          <Button className="self-start" onClick={() => setup.refetch()}>
            Try again
          </Button>
        )}
      </div>
    );
  }
  if (!setup.data.video_url) {
    return (
      <p className="text-muted-foreground">
        {setup.data.status === "uploading"
          ? "This game isn't uploaded yet. You can set up its court when the upload is done."
          : "The video isn't available right now, so its court can't be set up."}
      </p>
    );
  }
  return <CourtSetup setup={setup.data} videoUrl={setup.data.video_url} startAt={startAt} />;
}

function CourtSetup({
  setup,
  videoUrl,
  startAt,
}: {
  setup: Setup;
  videoUrl: string;
  startAt: number | null;
}) {
  const videoId = setup.video_id;
  // Someone who comes from a gap in the mapping wants to repair the court that is in use.
  const first = startAt === null ? setup.latest : (setup.applied ?? setup.latest);

  // What was marked before the page was left or reloaded, if it wasn't checked yet.
  const [draft] = useState((): Draft | null =>
    JSON.parse(sessionStorage.getItem(draftKey(videoId, first?.id ?? null)) ?? "null"),
  );
  const [start] = useState((): Draft => {
    if (draft) return draft;
    const known = first ? knownLength(first) : "";
    const shots = shotsFrom(first?.keyframes ?? []);
    return { level: first?.level ?? null, typed: known, measure: known === "", shots };
  });
  const [chosen, setLevel] = useState(start.level);
  const level = chosen ?? "hs"; // matters only once there are points, and those need a choice
  const [typed, setTyped] = useState(start.typed);
  const [measure, setMeasure] = useState(start.measure);
  const lengthFt = measure ? null : parseLength(typed);
  const spec = courtSpec(level, lengthFt);

  const [marks, dispatch] = useReducer(changeMarks, null, () =>
    startMarks(start.shots, startAt !== null),
  );
  const [editing, setEditing] = useState(
    // Why a check was refused stays on screen while its points are corrected.
    startAt !== null || (draft !== null && stepOf(first, false) !== "mark"),
  );
  const [sent, setSent] = useState<CourtCalibration | null>(first);
  const poll = useQuery({
    queryKey: ["calibration", videoId, sent?.id],
    queryFn: () => api.getCalibration(videoId, sent!.id),
    enabled: sent?.status === "checking" && !editing,
    refetchInterval: ({ state }) =>
      (state.data && state.data.status !== "checking") || isRefusal(state.error) ? false : POLL_MS,
    gcTime: 0,
  });
  const calibration = poll.data ?? sent;
  const step = isRefusal(poll.error) ? "mark" : stepOf(calibration, editing);

  const check = useMutation({
    mutationFn: (request: CourtRequest) => api.checkCourt(videoId, request),
    networkMode: "always",
    onSuccess: (answer) => {
      sessionStorage.removeItem(draftKey(videoId, lastCheck.current));
      lastCheck.current = answer.id;
      setSent(answer);
      setEditing(false);
    },
  });

  const lastCheck = useRef(first?.id ?? null);
  useEffect(() => {
    const now: Draft = { level: chosen, typed, measure, shots: marks.shots };
    if ((Object.keys(now) as (keyof Draft)[]).every((key) => now[key] === start[key])) return;
    sessionStorage.setItem(draftKey(videoId, lastCheck.current), JSON.stringify(now));
  }, [videoId, start, chosen, typed, measure, marks.shots]);

  const videoRef = useRef<HTMLVideoElement>(null);
  const seekTo = useRef(startAt);
  const [size, setSize] = useState<Size | null>(null);
  const [previewIndex, setPreviewIndex] = useState(0);
  const [showLines, setShowLines] = useState(true);
  const shot = marks.current === null ? null : marks.shots[marks.current];
  const preview = step === "result" ? calibration?.preview[previewIndex] : undefined;
  const wanted = step === "result" ? (preview?.timestamp_s ?? null) : (shot?.time ?? null);
  const pictures = usePictures(videoRef, wanted);
  const picture = wanted === null ? null : pictures.at(wanted);
  const [taking, setTaking] = useState(false);


  const flagged = shot && step === "mark" ? flaggedPoints(calibration, shot) : [];
  const swapped = shot && size ? mixedUp(shot.points, spec, size.width) : [];
  const missing = whatIsMissing(marks.shots, spec);
  const badLength = !measure && lengthFt === null;

  const send = (request: CourtRequest) => {
    setPreviewIndex(0);
    setShowLines(true);
    check.mutate(request);
  };
  const changeLevel = (to: CourtLevel) => {
    setLevel(to);
    dispatch({ type: "level", spec: courtSpec(to) });
  };
  const switchLevel = (to: CourtLevel) => {
    changeLevel(to);
    answerRef.current?.focus(); // the button is gone, and what to do next is there
  };
  const trySaved = (court: SavedCourt, picturesOf: Size) => {
    // In case the camera has moved: the floor is still the same, so keep its level and length.
    changeLevel(court.level);
    setTyped(String(Number(court.length_ft.toFixed(2))));
    setMeasure(false);
    send({
      ...courtRequest([], court.level, null, picturesOf),
      saved_court_id: court.id,
    });
  };
  const findAt = (time: number) => {
    setEditing(true);
    dispatch({ type: "find" });
    if (videoRef.current) videoRef.current.currentTime = time;
  };
  const take = async () => {
    setTaking(true);
    const time = await pictures.take();
    setTaking(false);
    if (time !== null) dispatch({ type: "add", time });
  };
  const skipBy = (seconds: number) => {
    if (videoRef.current) videoRef.current.currentTime += seconds;
  };
  const nudge = (key: string) => {
    if (!shot || !marks.selected || !size) return;
    const at = arrowStep(shot.points[marks.selected], key, false, size);
    if (at) dispatch({ type: "move", at });
  };

  const finding = step === "mark" && !shot;
  // The button that led here is gone, so take keyboards and screen readers to what replaced it:
  // the answer, or the picture to mark.
  const answerRef = useRef<HTMLDivElement>(null);
  const workRef = useRef<HTMLDivElement>(null);
  const place = finding ? "find" : step === "mark" && editing ? "edit" : step;
  const lastPlace = useRef(place);
  useEffect(() => {
    const before = lastPlace.current;
    if (before === place) return;
    lastPlace.current = place;
    const toWork = place === "find" || place === "edit" || before === "find";
    const picture = workRef.current?.querySelector<HTMLElement>("[role=application]");
    (toWork ? (picture ?? workRef.current) : answerRef.current)?.focus();
  }, [place]);

  const covered = step === "result" || shot !== null;
  const picker = shot && {
    spec,
    shot,
    asked: marks.asked,
    selected: marks.selected,
    flagged: [...flagged, ...swapped],
    dispatch,
  };

  return (
    <div className="flex flex-col gap-5 dark:[color-scheme:dark]">
      {setup.status === "processing" && (
        <p className="rounded-lg border px-3 py-2 text-sm">
          This game is being analyzed right now. You can already set up its court, and start the
          mapping when the analysis is done.
        </p>
      )}

      <div ref={answerRef} tabIndex={-1} className="flex flex-col gap-3 outline-none empty:hidden">
        {step === "mark" && (
          <>
            {check.isError || isRefusal(poll.error) ? (
              <Alert variant="destructive">
                <AlertTitle>We couldn&apos;t check the court</AlertTitle>
                <AlertDescription>
                  {courtErrorMessage(check.error ?? poll.error)}
                </AlertDescription>
              </Alert>
            ) : (
              !editing && <Outcome calibration={calibration} onLevel={switchLevel} level={level} />
            )}
            {marks.shots.length === 0 && (
              <p className="max-w-3xl text-muted-foreground">
                Show us where the lines of your court are, and we&apos;ll map every player onto it.
                Choose a picture, click a few points on the floor, and check the result.
                It&apos;s easiest on a computer.
              </p>
            )}
          </>
        )}
        {step === "checking" && (
          <p className="flex items-center gap-3 text-base" role="status">
            <Loader2 className="size-5 shrink-0 animate-spin" aria-hidden="true" />
            Checking your court against the painted lines. This usually takes about a minute, and
            longer with many pictures.
          </p>
        )}
        {step === "result" && calibration && (
          <h2 className="text-lg font-medium">
            {calibration.applied ? "The court of this game" : "Do the lines match?"}
          </h2>
        )}
      </div>

      {step === "mark" && marks.shots.length === 0 && setup.saved_courts.length > 0 && (
        <SavedCourts
          courts={setup.saved_courts}
          onTry={size && ((court) => trySaved(court, size))}
          trying={check.isPending}
        />
      )}

      {step === "mark" && (
        <div className="flex flex-wrap gap-x-10 gap-y-4">
          <Choice legend="Court lines">
            {(Object.keys(LEVELS) as CourtLevel[]).map((name) => (
              <Radio
                key={name}
                name="level"
                checked={chosen === name}
                onChange={() => changeLevel(name)}
              >
                {LEVELS[name].label}
              </Radio>
            ))}
          </Choice>
          <Choice legend="Length of the floor">
            <Radio name="length" checked={measure} onChange={() => setMeasure(true)}>
              Measure it from the lines
            </Radio>
            <Radio name="length" checked={!measure} onChange={() => setMeasure(false)}>
              I know it
            </Radio>
            {!measure && (
              <span className="flex items-center gap-2 text-sm">
                <Input
                  aria-label="Length in feet"
                  aria-invalid={badLength && typed !== ""}
                  inputMode="decimal"
                  className="w-20"
                  value={typed}
                  onChange={(event) => setTyped(event.target.value)}
                />
                ft
              </span>
            )}
          </Choice>
        </div>
      )}

      <div className="grid items-start gap-x-6 gap-y-5 lg:grid-cols-[minmax(0,1fr)_21rem]">
        <div ref={workRef} tabIndex={-1} className="flex min-w-0 flex-col gap-3 outline-none">
          {finding && (
            <>
              <h2 className="text-lg font-medium">
                {marks.shots.length === 0
                  ? "Find a good picture in the video"
                  : "Find another picture in the video"}
              </h2>
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  onClick={take}
                  disabled={!chosen || !size || taking}
                  focusableWhenDisabled
                  className="data-disabled:opacity-50"
                  aria-describedby={chosen ? undefined : "choose-first"}
                >
                  {taking ? "Taking the picture…" : "Use this picture"}
                </Button>
                {!chosen && (
                  <span id="choose-first" className="text-sm text-muted-foreground">
                    First choose the court lines: high school, college or NBA.
                  </span>
                )}
                {marks.shots.length > 0 && (
                  <Button variant="outline" onClick={() => dispatch({ type: "show", index: 0 })}>
                    Cancel
                  </Button>
                )}
                <span className="flex gap-1 sm:ml-auto">
                  {[-10, -1, 1, 10].map((seconds) => (
                    <Button
                      key={seconds}
                      variant="outline"
                      aria-label={`${Math.abs(seconds)} ${Math.abs(seconds) === 1 ? "second" : "seconds"} ${seconds < 0 ? "back" : "forward"}`}
                      onClick={() => skipBy(seconds)}
                    >
                      {seconds < 0 ? "−" : "+"}
                      {Math.abs(seconds)} s
                    </Button>
                  ))}
                </span>
              </div>
            </>
          )}
          {step === "mark" && shot && (
            <>
              {marks.shots.length > 1 && (
                <Tabs
                  label="Pictures"
                  times={marks.shots.map(({ time }) => time)}
                  current={marks.current!}
                  onShow={(index) => dispatch({ type: "show", index })}
                />
              )}
              <Prompt asked={marks.asked} enough={!missing} />
            </>
          )}
          {step === "result" && calibration && calibration.preview.length > 1 && (
            <Tabs
              label="Pictures"
              times={calibration.preview.map(({ timestamp_s }) => timestamp_s)}
              current={previewIndex}
              onShow={setPreviewIndex}
            />
          )}

          <VideoStage
            src={videoUrl}
            renewSrc={async () => (await api.getCourt(videoId)).video_url}
            videoRef={videoRef}
            size={size}
            onSize={(measured) => {
              setSize(measured);
              if (seekTo.current !== null) videoRef.current!.currentTime = seekTo.current;
              seekTo.current = null;
            }}
          >
            {covered &&
              (picture ? (
                <PictureView
                  // Forgets the pointer and the keyboard's place of another picture.
                  key={picture.time}
                  picture={picture}
                  lines={showLines ? preview?.lines : undefined}
                  marking={step === "mark" && picker ? picker : undefined}
                />
              ) : (
                <div className="absolute inset-0 flex items-center justify-center bg-black text-sm text-white">
                  <p role="status">Getting the picture from the video…</p>
                </div>
              ))}
          </VideoStage>

          {step === "mark" && shot && (
            <>
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  variant="outline"
                  onClick={() => dispatch({ type: "skip" })}
                  disabled={!marks.asked}
                  focusableWhenDisabled
                  className="data-disabled:opacity-50"
                >
                  I can&apos;t see it
                </Button>
                <Button
                  variant="outline"
                  onClick={() => dispatch({ type: "undo" })}
                  disabled={marks.past.length === 0}
                  focusableWhenDisabled
                  className="data-disabled:opacity-50"
                >
                  <Undo2 aria-hidden="true" />
                  Undo
                </Button>
                <fieldset className="flex items-center gap-1 sm:ml-auto">
                  <legend className="sr-only">Move the selected point by one pixel</legend>
                  {(
                    [
                      ["ArrowLeft", "left", ArrowLeft],
                      ["ArrowUp", "up", ArrowUp],
                      ["ArrowDown", "down", ArrowDown],
                      ["ArrowRight", "right", ArrowRight],
                    ] as const
                  ).map(([key, way, Icon]) => (
                    <Button
                      key={key}
                      variant="outline"
                      size="icon-lg"
                      aria-label={`Move the point ${way}`}
                      onClick={() => nudge(key)}
                      disabled={!marks.selected}
                      focusableWhenDisabled
                      className="data-disabled:opacity-50"
                    >
                      <Icon aria-hidden="true" />
                    </Button>
                  ))}
                </fieldset>
              </div>
              {swapped.length > 0 && (
                <p role="status" className="text-sm text-destructive">
                  {swapped.length === Object.keys(shot.points).length
                    ? "Left and right, or near and far, look swapped. Both are as you see them in the picture: near is the side closer to the camera."
                    : `Something looks mixed up here: ${swapped.map(landmarkLabel).join("; ")}. Check that left and right, and near and far, are the right way around.`}
                </p>
              )}
              <p className="text-sm text-muted-foreground">
                If the floor has lines for several sports, follow only the basketball lines, and of
                two 3-point lines the one for {levelWord(level)}.
              </p>
              {/* Not on phones, to have the diagram next to the picture. */}
              <p id="picture-keys" className="hidden text-sm text-muted-foreground sm:block">
                Drag a point to correct it, or move it with the arrow keys (hold Shift for bigger
                steps). By keyboard alone: arrow keys to the spot, Enter to mark it, Enter again for
                the next point, Delete to remove it.
              </p>
            </>
          )}
        </div>

        <div className="flex min-w-0 flex-col gap-4">
          {finding && (
            <div className="flex flex-col gap-2 text-sm text-muted-foreground">
              <h3 className="font-medium text-foreground">A good picture</h3>
              <ul className="flex list-disc flex-col gap-1 pl-4">
                <li>shows the half-court line and one whole end of the court</li>
                <li>has few players standing on the lines</li>
                <li>is sharp, not taken while the camera swings around</li>
              </ul>
              <p>
                {marks.shots.length === 0
                  ? "If your camera turns or zooms during the game, you can add a picture of the other end after this one."
                  : `Mark at least ${MIN_POINTS_MORE} points in it. The points you already have stay.`}
              </p>
            </div>
          )}
          {step === "mark" && picker && (
            <>
              <Choice legend="This picture shows">
                {(
                  [
                    ["left", "Left end"],
                    ["right", "Right end"],
                    ["both", "Both ends"],
                  ] as [Part, string][]
                ).map(([part, label]) => (
                  <Radio
                    key={part}
                    name="part"
                    checked={picker.shot.part === part}
                    onChange={() => dispatch({ type: "part", part })}
                  >
                    {label}
                  </Radio>
                ))}
              </Choice>
              <LandmarkDiagram {...picker} />
              <div className="flex flex-col gap-2">
                <p role="status" className="text-sm">
                  {badLength
                    ? `Type in a length over ${LENGTH_FT.over} and up to ${LENGTH_FT.upTo} feet, or have it measured.`
                    : (missing ?? "That's enough to check. More points make it more accurate.")}
                </p>
                <Button
                  size="lg"
                  disabled={!!missing || badLength || !size || check.isPending}
                  focusableWhenDisabled
                  className="data-disabled:opacity-50"
                  onClick={() => size && send(courtRequest(marks.shots, level, lengthFt, size))}
                >
                  {check.isPending ? "Sending…" : "Check the court"}
                </Button>
              </div>
              <LandmarkSelect
                spec={spec}
                shot={picker.shot}
                label="Mark a different point…"
                onPick={(name) => dispatch({ type: "ask", name })}
              />
              <MarkedPoints {...picker} />
              <div className="flex flex-wrap gap-2">
                <Button
                  variant="outline"
                  onClick={() => dispatch({ type: "find" })}
                  disabled={marks.shots.length >= MAX_SHOTS}
                >
                  <Plus aria-hidden="true" />
                  Add another picture
                </Button>
                <Button variant="outline" onClick={() => dispatch({ type: "drop" })}>
                  Remove this picture
                </Button>
              </div>
              <p className="text-sm text-muted-foreground">
                Does your camera turn or zoom during the game? Then add a picture of the other end
                of the court too.
              </p>
            </>
          )}
          {step === "checking" && (
            <Button variant="outline" className="self-start" onClick={() => setEditing(true)}>
              Change the points
            </Button>
          )}
          {step === "result" && calibration && (
            <Result
              setup={setup}
              calibration={calibration}
              showLines={showLines}
              onShowLines={setShowLines}
              onEdit={() => setEditing(true)}
              onGap={findAt}
            />
          )}
        </div>
      </div>
    </div>
  );
}

function isRefusal(error: unknown): boolean {
  return error instanceof ApiError && error.status < 500;
}

/** What to put in the length box for a court from an earlier visit; nothing to have it measured. */
function knownLength({ length_ft, keyframes, court }: CourtCalibration): string {
  // A saved court comes without points to measure anything with.
  const known = length_ft ?? (keyframes.length === 0 ? court?.length_ft : null);
  return known ? String(Number(known.toFixed(2))) : "";
}

/** Which point to click now, and where it is. */
function Prompt({ asked, enough }: { asked: string | null; enough: boolean }) {
  return (
    <div
      role="status"
      // As high for a long text as for a short one, so that the picture below stays in place.
      className="flex min-h-26 flex-col gap-0.5 rounded-lg border-l-4 border-sky-500 bg-muted px-3 py-2 sm:min-h-16"
    >
      {asked ? (
        <>
          <p className="text-base">
            Click: <strong className="font-semibold">{landmarkLabel(asked)}</strong>
          </p>
          {/* The usual gray is too faint on this background (4.35:1). */}
          <p className="text-sm text-foreground/75">
            {landmarkHint(asked)}
            {/_(corner|baseline)_|^halfcourt_/.test(asked) &&
              " If the edge is a wide painted border, use its inside edge."}
          </p>
        </>
      ) : (
        <p>
          {enough
            ? "That's all we need from this picture. Check the court, or choose more points on the diagram."
            : "Those were the easy ones. Choose more points on the diagram, or add a picture that shows more of the court."}
        </p>
      )}
    </div>
  );
}

/** Why the last check didn't work out. */
function Outcome({
  calibration,
  level,
  onLevel,
}: {
  calibration: CourtCalibration | null;
  level: CourtLevel;
  onLevel: (level: CourtLevel) => void;
}) {
  if (calibration?.status === "failed") {
    return (
      <Alert variant="destructive">
        <AlertTitle>The check didn&apos;t finish</AlertTitle>
        <AlertDescription>
          That was our fault. Your points are still here, so you can check the court again.
        </AlertDescription>
      </Alert>
    );
  }
  if (calibration?.status !== "rejected") return null;
  const better = calibration.problems.find(({ better_level }) => better_level)?.better_level;
  return (
    <Alert variant="destructive">
      <AlertTitle>This court doesn&apos;t fit yet</AlertTitle>
      <AlertDescription className="flex flex-col items-start gap-2">
        {problemMessages(calibration).map((message) => (
          <span key={message}>{message}</span>
        ))}
        {better && better !== level && (
          <Button variant="outline" className="text-foreground" onClick={() => onLevel(better)}>
            Switch to {levelWord(better)} lines
          </Button>
        )}
        {better === level && <span>You switched to them. Now check the court again.</span>}
      </AlertDescription>
    </Alert>
  );
}

function SavedCourts({
  courts,
  onTry,
  trying,
}: {
  courts: SavedCourt[];
  /** Null until the video has loaded. */
  onTry: ((court: SavedCourt) => void) | null;
  trying: boolean;
}) {
  const [removed, setRemoved] = useState<string[]>([]);
  const left = courts.filter(({ id }) => !removed.includes(id));
  if (left.length === 0) return null;
  return (
    <Card size="sm">
      <CardHeader>
        <CardTitle>Same gym as before?</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        <p className="text-muted-foreground">
          If this was filmed by the same camera in the same spot, there may be nothing to click.
        </p>
        <ul className="flex flex-col gap-2">
          {left.map((court) => (
            <li key={court.id} className="flex flex-wrap items-center gap-2">
              <span className="min-w-0 flex-1 basis-48 wrap-anywhere">
                <span className="font-medium">{court.name}</span>{" "}
                <span className="text-muted-foreground">
                  {LEVELS[court.level].label}, {formatFeet(court.length_ft)}
                </span>
              </span>
              <Button
                variant="outline"
                aria-label={`Try ${court.name}`}
                disabled={!onTry || trying}
                onClick={() => onTry?.(court)}
              >
                Try this court
              </Button>
              <ForgetCourt court={court} onDone={() => setRemoved((ids) => [...ids, court.id])} />
            </li>
          ))}
        </ul>
      </CardContent>
    </Card>
  );
}

function ForgetCourt({ court, onDone }: { court: SavedCourt; onDone: () => void }) {
  const forget = useMutation({
    mutationFn: () => api.deleteSavedCourt(court.id),
    networkMode: "always",
    onSuccess: onDone,
  });
  return (
    <AlertDialog onOpenChange={(open) => open && forget.reset()}>
      <AlertDialogTrigger
        render={<Button variant="ghost" aria-label={`Delete the saved court ${court.name}`} />}
      >
        Delete
      </AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogTitle className="wrap-anywhere">
          Delete &ldquo;{court.name}&rdquo;?
        </AlertDialogTitle>
        <AlertDialogDescription>
          Games that already use this court keep it. For new games there, you&apos;d mark the points
          again.
        </AlertDialogDescription>
        {forget.isError && (
          <p role="alert" className="text-destructive">
            {errorMessage(forget.error)}
          </p>
        )}
        <div className="flex justify-end gap-2">
          <AlertDialogClose render={<Button variant="outline" />}>Keep it</AlertDialogClose>
          <Button
            variant="destructive"
            onClick={() => forget.mutate()}
            disabled={forget.isPending}
            focusableWhenDisabled
          >
            {forget.isPending ? "Deleting…" : "Delete court"}
          </Button>
        </div>
      </AlertDialogContent>
    </AlertDialog>
  );
}

/** The solved court: to be judged by eye, or in use already. */
function Result({
  setup,
  calibration,
  showLines,
  onShowLines,
  onEdit,
  onGap,
}: {
  setup: Setup;
  calibration: CourtCalibration;
  showLines: boolean;
  onShowLines: (show: boolean) => void;
  onEdit: () => void;
  /** Opens the video at a moment to mark another picture there. */
  onGap: (time: number) => void;
}) {
  const router = useRouter();
  const queryClient = useQueryClient();
  const [saving, setSaving] = useState(false);
  const [name, setName] = useState("");
  const { mapping, applied, court, level } = calibration;
  const apply = useMutation({
    mutationFn: () =>
      api.applyCalibration(setup.video_id, calibration.id, saving ? name.trim() : null),
    networkMode: "always",
    onSettled: () => queryClient.invalidateQueries({ queryKey: ["videos"] }),
  });
  const starting = apply.isPending || apply.isSuccess;
  // A bouncing mouse button clicks twice before `starting` is on screen. The second request would
  // be refused, and the page would say that the mapping didn't start.
  const sending = useRef(false);
  const drifted = mapping ? driftedGaps(mapping) : [];
  const lost = mapping && lostNote(mapping);

  return (
    <>
      {!applied && (
        <p className="text-sm">
          The pink lines are where we think the court is. They should lie on the painted lines
          everywhere, also in the far corners. Only the center circle may differ, if your floor has
          a larger logo ring there. Turn the lines off and on to compare, and point at a spot to see
          it enlarged.
        </p>
      )}
      <label className="flex cursor-pointer items-center gap-2 text-sm">
        <input
          type="checkbox"
          className="size-4 accent-primary"
          checked={showLines}
          onChange={(event) => onShowLines(event.target.checked)}
        />
        Show the lines
      </label>
      {court && <p className="text-sm">{lengthNote(level, court)}</p>}

      {applied && !mapping && <p className="text-sm">The game is being mapped with it right now.</p>}
      {mapping && (
        <div className="flex flex-col gap-2 text-sm">
          <p>{mappedNote(mapping)}</p>
          {lost && <p className="text-muted-foreground">{lost}</p>}
          {drifted.length > 0 && (
            <>
              <p>
                At these moments we lost track of the lines. Marking a picture from one of them can
                fix that:
              </p>
              <ul className="flex flex-wrap gap-2">
                {drifted.slice(0, 8).map(({ start_s, end_s }) => (
                  <li key={start_s}>
                    <Button variant="outline" onClick={() => onGap((start_s + end_s) / 2)}>
                      {formatTime(start_s)} – {formatTime(end_s)}
                    </Button>
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      )}

      {applied ? (
        <div className="flex flex-wrap gap-2">
          <Link href={`/videos/${setup.video_id}`} className={buttonVariants()}>
            Watch the game
          </Link>
          <Button variant="outline" onClick={onEdit}>
            Change the points
          </Button>
        </div>
      ) : (
        <form
          className="flex flex-col gap-3"
          onSubmit={(event) => {
            event.preventDefault();
            if (sending.current) return;
            sending.current = true;
            apply.mutate(undefined, {
              onSuccess: ({ job_id }) => router.push(`/jobs/${job_id}`),
              onError: () => {
                sending.current = false;
              },
            });
          }}
        >
          <label className="flex cursor-pointer items-start gap-2 text-sm">
            <input
              type="checkbox"
              className="mt-0.5 size-4 accent-primary"
              checked={saving}
              onChange={(event) => setSaving(event.target.checked)}
            />
            Save this court for other games filmed by the same camera in the same spot
          </label>
          {saving && (
            <Input
              aria-label="Name of the court"
              placeholder="Home gym"
              required
              pattern=".*\S.*"
              maxLength={100}
              value={name}
              onChange={(event) => setName(event.target.value)}
            />
          )}
          {setup.applied && (
            <p className="text-sm text-muted-foreground">
              Until you map the game again, it keeps the court it has.
            </p>
          )}
          {apply.isError && (
            <Alert variant="destructive">
              <AlertTitle>We couldn&apos;t start the mapping</AlertTitle>
              <AlertDescription>{courtErrorMessage(apply.error)}</AlertDescription>
            </Alert>
          )}
          <div className="flex flex-wrap gap-2">
            <Button
              type="submit"
              disabled={starting}
              focusableWhenDisabled
              className="data-disabled:opacity-50"
            >
              {starting ? "Starting…" : "They match: map the game"}
            </Button>
            <Button variant="outline" onClick={onEdit} disabled={starting}>
              No, change the points
            </Button>
          </div>
        </form>
      )}
    </>
  );
}

function Tabs({
  label,
  times,
  current,
  onShow,
}: {
  label: string;
  times: number[];
  current: number;
  onShow: (index: number) => void;
}) {
  return (
    <div role="group" aria-label={label} className="flex flex-wrap gap-1">
      {times.map((time, i) => (
        <Button
          key={time}
          variant={i === current ? "secondary" : "ghost"}
          aria-pressed={i === current}
          onClick={() => onShow(i)}
        >
          Picture at {formatTime(time)}
        </Button>
      ))}
    </div>
  );
}

function Choice({ legend, children }: { legend: string; children: ReactNode }) {
  return (
    <fieldset className="flex min-h-8 flex-wrap items-center gap-x-4 gap-y-2">
      <legend className="mb-1 text-sm font-medium">{legend}</legend>
      {children}
    </fieldset>
  );
}

function Radio({
  name,
  checked,
  onChange,
  children,
}: {
  name: string;
  checked: boolean;
  onChange: () => void;
  children: ReactNode;
}) {
  return (
    <label className="flex cursor-pointer items-center gap-2 text-sm">
      <input
        type="radio"
        name={name}
        className="size-4 accent-primary"
        checked={checked}
        onChange={onChange}
      />
      {children}
    </label>
  );
}
