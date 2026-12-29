# M3 automatic labelling

## Harvard vs. Duke full replay

From `backend` in PowerShell, open the local review for the 200 samples from
the first 46 minutes. Keep the original WebM at the repository root. The
command resumes cached work or runs missing detections on the laptop GPU.

```powershell
$python = "$HOME/.venvs/nextup-cuda/Scripts/python.exe"
$root = "$HOME/nextup-data/labeling/g006-batch1"
& $python -m tracking.autolabel --batch "$root/g006-a" --review --port 8215
```

The HD profile checks the file hash, seeks by presentation timestamp and compares
the decoded centre picture with the sampled JPEG. The broadcast runs at 60000/1001
fps. Every second frame in a window of up to 12 source frames on either side
provides the same time coverage as the earlier 360p trial. The ball detector runs
at 1080p and 720p, with all boxes, hints and slow replay in original coordinates.
Use **M** to replay and **F** to zoom to the ball. Check for camera cuts, graphics,
spectators and people on the bench. A dashed ring is a hint only.

The first assisted draft has 1,196 player boxes, 212 referee boxes and 93 ball
boxes. It added 15 players and one referee to the teacher's suggestions. In 71
of the 98 pictures with no referee suggestion, the draft also shows at most
three players. Check the camera framing before treating an absent box as a miss.
These are review counts. Only a person can confirm the labels.

| Where to look | Frames | Review action |
| --- | ---: | --- |
| More than ten players | 14 | Check for duplicates, substitutes and officials |
| Ball score at least 0.5 | 84 | Check location and size |
| Ball score below 0.5 | 9 | Check for false positives |
| Ball estimate only | 1 | Replay `g006-a_0026040` and box only a visible ball |
| No ball suggestion or estimate | 106 | Check hands, rim, edge of picture and cutaways |

Append `?frame=g006-a_0017700` to the review URL to check the extra referee.
To reopen a particular draft after a registry or model change, use the exact
`tracking.review.frames --batch ... --auto ...` command printed at export.

The final segment, from 46:30 to the end, has a separate 100-frame review with
five blind frames. It uses the standard three-class teacher without automatic
training drafts. Open it in a second terminal from `backend`.

```powershell
& "$HOME/.venvs/nextup-cuda/Scripts/python.exe" -m tracking.review.frames --batch "$HOME/nextup-data/labeling/g006-batch1/g006-b" --port 8216
```

Both batches are internal only. The unused 30 seconds separate adjacent frames.
The broadcaster can still repeat a play, so check for repeats before training
on this game. Neither training recipe includes it. The initial detector reports
measure agreement with uncorrected suggestions. For held-out scores, finish
the second review, point `tracking/evalsets/g006-b.yaml` at the resulting
`corrected/labels`, set `labels_status: corrected` and run the commands below.
Use the ball report for basketball and the player model for people.

```powershell
& $python -m tracking.evaluate detect --evalset g006-b --weights tracking/weights/players-v1.pt --threshold product --device 0 --out "$root/players-checked.json"
& $python -m tracking.evaluate_ball detect --evalset g006-b --weights tracking/weights/ball-v1/best.pt --device 0 --out "$root/ball-checked.json"
```

### Rebuilding from the original

Only use new, empty output directories. Set `$root` to a fresh folder if either
batch already exists. Use the same `$python` as above. Sampling considers one
frame in 60, then uses the standard four-second spacing and thumbnail diversity
rules. Keep the two-class teacher as the source for `tracking.autolabel`.

```powershell
$video = (Get-ChildItem .. -Filter "Harvard*Duke*Yh4ppoz3lmE*.webm").FullName
$raw = Join-Path $env:TEMP ("nextup-g006-" + [guid]::NewGuid())
& $python -m tracking.labeling sample --video $video --group g006-a --out "$raw/g006-a" --candidate-step 60 --max-frames 200 --jpeg-quality 98 --no-prelabel
& $python -m tracking.labeling teacher --batch "$raw/g006-a" --out "$root/g006-a" --classes "player,referee" --device 0
& $python -m tracking.labeling sample --video $video --group g006-b --out "$raw/g006-b" --candidate-step 60 --max-frames 100 --jpeg-quality 98 --no-prelabel
& $python -m tracking.labeling teacher --batch "$raw/g006-b" --out "$root/g006-b" --device 0
```

## Broadcast trial with videoplayback.mp4

From `backend` in PowerShell, reopen the cached 200-frame draft on its own port.
Use the existing CUDA environment with the laptop connected to power if detection
needs to run again. The first game and the source labels have separate review state.

```powershell
$batch = "$HOME/nextup-data/labeling/g002-top200/g002-a"
& "$HOME/.venvs/nextup-cuda/Scripts/python.exe" -m tracking.autolabel --batch $batch --review --port 8213
```

This profile uses the registered training portion of the 640×360 broadcast.
It reads the original MP4 locally and checks the centre against each sample.
It uses the two-class teacher draft for people and adds candidates supported
by the general detector and multiple role detections. It skips the panorama
calibration and game 1 scene prompt. Leave off `--context` for this camera.
The second draft matches detections one-to-one before looking for additional
people. It checks each referee against nearby frames when the person detector
has low confidence. Existing reviews remain in their own draft directories.
If the previous page is open, add `--port 8214` in place of `--port 8213`.
Append `?frame=g002-a_0025680` to both review URLs to inspect the same moment
even when the order changes.

The ball-v1 checkpoint runs at native and enlarged scales on up to six frames
either side of each sample and the sample itself. The general detector contributes
extra centre-frame candidates. Size filtering rejects the round broadcast graphic.
Only a detection on the target frame with supporting motion can generate a ball box.
The reviewer receives losslessly encoded frames over loopback. All footage stays local.

| Ball result | Frames | Review action |
| --- | ---: | --- |
| Detected with score at least 0.5 | 104 | Check position and size |
| Detected with lower score | 44 | Check for false positives |
| Estimate only | 19 | Inspect the dashed ring and draw only if visible |
| No suggestion | 33 | Replay the movement and leave an invisible ball unboxed |

These counts measure suggestions, not accuracy. **M** plays the short sequence at
eight frames per second. Press **M** again to stop. Either way, edits apply only
to the target frame. **F** toggles between full view and the ball or estimate.
To draw a missing ball, move the pointer off the boxes, press **Esc**, then **B**
and drag. Hold **Shift** while dragging to draw over an existing box.
The dashed estimate is never saved as a label. Replay and estimates are hidden
on blind frames. The comparison command below currently scores people only.

## How much does source detail help?

Run `python -m tracking.autolabel.quality` from the CUDA environment in
`backend`. It compares native E-BARD validation frames with the same 180 frames
reduced to 640×360 by area averaging and enlarged back to 1280×720 by bilinear
interpolation. Both passes use the same players-v1 and ball-v1 weights, input
size 1280, confidence threshold 0.25 and one-to-one matches within class at
IoU 0.5. A crowded player overlaps another labelled person at IoU 0.15 or above.

| Correct detections / reference boxes | Simulated 360p | Native 720p |
| --- | ---: | ---: |
| All players | 1,464 / 1,528 | 1,473 / 1,528 |
| Overlapping players | 473 / 527 | 480 / 527 |
| Referees | 365 / 393 | 366 / 393 |
| Basketball | 124 / 155 | 124 / 155 |

Unmatched predictions also increased from 76 to 84 for players, 29 to 33 for
referees, and 26 to 29 for balls. This still-image diagnostic isolates sampling
detail. It cannot measure the effects of the original stream's compression,
camera framing, frame rate or motion tracking. For a direct comparison, obtain
the same broadcast in native HD, align matching plays, and check each version
against the same independently labelled moments. Include screens, crosses and
referees at the edge. Keep both versions of a play in the same data split.

## Panorama trial

The first trial keeps all 50 training frames from `g001-a`, including the difficult
ones. The old crop reviewer could only swap roles. It proposed more than ten players
on 42 frames. Use that count as a warning, never as an accuracy score or a quota.

## Plan and scope

1. Re-detect people on the entire picture, then enlarge overlapping views of the
   far sideline. Merge duplicates. Check nearby frames from the same training span.
2. Register each picture to the calibrated panoramic camera. Use the projected
   feet, uniform, position and nearby detections to distinguish players, referees
   and bystanders. Allow officials and people throwing in outside the lines.
   Reject a bad camera fit instead of silently removing people.
3. Write a separate review batch. Keep the original basketball annotations, save
   additions and exclusions for inspection, and never alter an open review.
   All output is unverified until a person reviews it.
4. Test on a labelled public sample, including misses and extra boxes. Provide an
   optional cloud comparison using SAM for full-frame detection and Qwen3-VL 32B
   for context. The public pilot must have no way to select a school video.
5. Compare both drafts against the same independently checked training frames.
   Count missed players, missed referees, incorrect roles and extra detections.
   Record the time to correct each frame. Keep the held-out games sealed.
   Fine-tune the production detector only after obtaining reliable training labels.

## Acceptance

Keep the new draft if it reduces editing time and false positives without losing
player or referee recall on the checked sample. Inspect the far side, occlusions,
substitutions and inbound plays separately. A model agreeing with another model
does not establish accuracy. Model training, promotion and M3 gates stay separate.

## Run locally

From `backend` in PowerShell, use the existing CUDA environment. Plug the laptop in
and leave the GPU free. The stock YOLO26x and players-v1 weights must be present
locally. The optional scene check uses the installed, pinned `qwen3-vl:4b` through
a temporary loopback-only Ollama worker with cloud features disabled.

```powershell
$batch = "$HOME/nextup-data/labeling/g001-batch1-ball/g001-a"
& "$HOME/.venvs/nextup-cuda/Scripts/python.exe" -m tracking.autolabel --batch $batch --context --review
```

- Use `--limit 3` alone with `--batch` to check three frames before a longer run.
  Repeat without the limit to finish. Observations and scene answers are cached
  per frame. Omit `--context` to skip Ollama. Use `--device cpu` for CPU detection.
- Only the registered game 1 training groups `g001-a` and `g001-c` use this calibration.
  Camera registration uses a fixed panorama and a training reference. A bad fit,
  wrong frame, changed source or partial run blocks export. A new gym, uniform
  scheme or camera needs a new calibration and a fresh check of the decision rules.
- The detector combines the full frame and three enlarged far-side views with
  the basketball detector. A mirrored pass and matches five frames to either
  side contribute role votes. Camera motion is removed before matching. People
  standing still on court remain eligible. The scene model sees a marked frame
  and up to four corresponding crops. A vote alone cannot erase an on-court player.
- Each draft in `~/nextup-data/autolabel/<group>/<run>/draft-*` has separate
  suggestions, review state and corrected labels. No image is copied there.
  `summary.json` compares suggestions to the source detector. `prelabels.jsonl`
  records flags and exclusions by candidate index in the observation cache.
  Scores indicate detection confidence, not the probability of a correct role.
- The review page opens on port 8212. **V** shows recoverable filtered candidates
  as dashed orange boxes. Click one to add a player, then press **R** for referee
  if needed. Drag to draw anyone both detectors missed. **Tab** cycles through
  doubtful boxes first. **Ctrl+Z** undoes an edit. **Space** confirms a frame.
  Blind frames hide all suggestions, including the filtered boxes.
- To reopen a specific version without running models, use the command printed at
  export. Keep the original batch and draft intact. A reviewed result appears in
  the draft's `corrected/labels` only after all frames are confirmed.

## Check the result

The 50-frame local trial used the optional scene model. The following are diagnostic
counts across exactly the same frames. No labels have been automatically confirmed.

| Warning | Earlier crop model | New draft |
| --- | ---: | ---: |
| More than ten players | 42 | 13 |
| Fewer than ten players | 2 | 22 |
| No referee suggested | 6 | 2 |

The new draft has 489 player and 115 referee boxes. It preserves all 22 basketball
labels. Check the 22 frames with fewer than ten first for missed players. Some players
can be outside the camera view. Overlaps, substitutions, officials outside the lines
and foreground spectators can still cause mistakes. A frame can have the expected
count and the wrong people. The camera calibration itself still needs human verification.

For a comparison after review, set `$draft` to the directory printed on export.
Use `--checked` to supply a separate, verified correction of these exact frames.
Otherwise the comparison uses this draft's completed review, which can favour
the suggestions the reviewer saw. Omit `--vision` if no earlier crop draft exists.

```powershell
.\.venv\Scripts\python.exe -m tracking.autolabel.audit --batch $batch --auto $draft --vision
```

The report matches people one-to-one at IoU 0.5 before comparing roles. A wrong
role is counted separately from a missing person or an extra box. Precision and
recall include class mistakes. The report excludes basketball boxes and remains
diagnostic. It cannot pass an M3 gate.

## Optional cloud experiment

The cloud worker is separate from local labelling. It uses
[SAM 3](https://huggingface.co/facebook/sam3) for still-image proposals and
[Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) for
roles on marked scenes and numbered close-ups. The worker and client both verify
the exact bytes of 20 public E-BARD validation images. Neither accepts a custom
image path. The reference boxes stay local. Never upload school footage or crops.

```powershell
.\.venv\Scripts\python.exe -m tracking.autolabel.pilot
& "$HOME/.venvs/nextup-cuda/Scripts/python.exe" -m tracking.autolabel.pilot --local-baseline
```

The first command checks inputs offline. The second scores the existing detector.
On this small public sample the baseline matched 150 of 156 players and 41 of
45 referees, with 18 extra players and 3 extra referees. The 21 extras could include
duplicates or localization errors. This sample does not measure school-film accuracy.

### Vultr or another existing SSH host

The runner uses one GPU. Its cloud code compares the visible SAM masks before
discarding overlapping rectangles. It returns scores for overlapping players,
all players and referees. The ball detector stays local. The pilot is inference
only. From `backend`, run this offline packaging check first.

```powershell
.\.venv\Scripts\python.exe -m tracking.autolabel.vultr
```

The billable pilot requires spending approval. Confirm the **whole instance**
price and region in [Vultr](https://docs.vultr.com/products/compute/instances/cloud-gpu/provisioning)
before provisioning. A single idle 80 GB A100 or H100 is the intended target.
Check access to [SAM 3](https://huggingface.co/facebook/sam3) in advance.
Use a dedicated Linux x86-64 GPU host with Python 3.12, a driver compatible with
CUDA 12.8 and enough disk for both models and dependencies. Allow at least
120 GB free for a cold install. Verify the host key and use an SSH config alias
such as `nextup-gpu` with key authentication. Do not copy the repository, film
or local credentials to the server.

On that host only, install the [CUDA wheels](https://pytorch.org/get-started/previous-versions/)
and use [Hugging Face login](https://huggingface.co/docs/huggingface_hub/en/guides/cli)
with a dedicated read-only token that can access SAM 3.

```bash
nvidia-smi
python3.12 -m venv ~/nextup-vision
source ~/nextup-vision/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==5.4.0 accelerate==1.12.0 pillow==11.3.0 scipy==1.16.2
hf auth login
```

From the local backend, check GPU memory and model access first. The check
sends only the worker code and contacts the model hub from the server. The
second command sends the 20 verified public images and returns predictions for
local scoring. A cache hit reuses the result.

```powershell
.\.venv\Scripts\python.exe -m tracking.autolabel.vultr --check-host nextup-gpu
.\.venv\Scripts\python.exe -m tracking.autolabel.vultr --run-public-pilot nextup-gpu
```

Results go in `~/nextup-data/autolabel/public/<sample>/vultr-*.json`.
The runner does not create, stop or destroy instances. The SSH timeout cannot
enforce a spending cap. Verify the local result, revoke the dedicated token,
and destroy the disposable host when done, including after any failure.
[Stopping a Vultr GPU leaves billing active](https://docs.vultr.com/products/compute/instances/cloud-gpu/management/stop-instance).

### Modal

The billable experiment has **not run**. It requires explicit spending approval,
an authenticated Modal environment, and a Modal secret named `nextup-hf` containing
`HF_TOKEN` with access to the gated SAM checkpoint. Only after approval, use
`python -m tracking.autolabel.pilot --paid-public-pilot` from the backend environment.
The configuration requests one H100, one container, a 45-minute function timeout
and no retries. These settings do not enforce a dollar cap. Reports are cached in
`~/nextup-data/autolabel/public`. Compare misses, extra boxes and incorrect roles
against the baseline before deciding whether the larger models are worth further work.
