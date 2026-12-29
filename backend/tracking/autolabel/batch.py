"""Build a separate, resumable automatic labelling batch from training frames."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from tracking.autolabel import acc, broadcast
from tracking.autolabel.decide import compare, repeated_positions, select
from tracking.autolabel.evidence import CALIBRATION, STOCK, Detectors, Film, observe
from tracking.config import DEFAULT_WEIGHTS
from tracking.footage import GROUPS_FILE, QUARANTINE_FILE, check_frames
from tracking.labeling import boxes_to_yolo_lines, frame_stem, read_yolo_labels, sha256_file
from tracking.review.serve import lock_folder, save_json

ROOT = Path.home() / "nextup-data" / "autolabel"
EVIDENCE_VERSION = 2
DRAFT_VERSION = 1


def source(batch):
    info = json.loads((batch / "batch.json").read_text("utf-8"))
    group = info["group_id"]
    frames = info["frames"]
    if info["kind"] != "labeling_batch" or not frames:
        raise ValueError("Expected a nonempty labelling batch")
    checked = check_frames(
        info["video"]["sha256"], group, [(f["frame_index"], f["timestamp_s"]) for f in frames]
    )
    if checked.held_out or info.get("quarantined"):
        raise ValueError("Held-out footage is excluded from automatic training drafts")
    if group not in {"g001-a", "g001-c"} and group not in broadcast.PROFILES:
        raise ValueError("No automatic labelling profile for this camera")
    names = yaml.safe_load((batch / "data.yaml").read_text("utf-8"))["names"]
    if names not in (["player", "referee"], ["player", "referee", "basketball"]):
        raise ValueError("Unexpected class order")
    if group in broadcast.PROFILES and names != ["player", "referee"]:
        raise ValueError("Use the original two-class broadcast batch to add basketball labels")
    digest = hashlib.sha256()
    for file in [batch / "batch.json", batch / "data.yaml"]:
        digest.update(sha256_file(file).encode())
    stems = set()
    for frame in frames:
        stem = frame_stem(group, frame["frame_index"])
        if frame["image"] != stem + ".jpg" or stem in stems:
            raise ValueError(f"Unexpected image for {stem}")
        stems.add(stem)
        for file in [batch / "images" / frame["image"], batch / "labels" / (stem + ".txt")]:
            digest.update(sha256_file(file).encode())
    return info, digest.hexdigest()


def collect(batch, limit=None, device="0"):
    info, fingerprint = source(batch)
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    stream = info["group_id"] in broadcast.PROFILES
    provenance = {
        "input_sha256": fingerprint,
        "version": EVIDENCE_VERSION,
        "device": device,
        "files": {
            p.name: sha256_file(p)
            for p in (
                STOCK,
                DEFAULT_WEIGHTS,
                broadcast.BALL if stream else CALIBRATION,
                GROUPS_FILE,
                QUARANTINE_FILE,
            )
        },
    }
    if stream:
        profile = broadcast.PROFILES[info["group_id"]]
        provenance["method"] = "broadcast-hd-1" if profile == broadcast.HD else "broadcast-1"
    key = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:20]
    cache = ROOT / info["group_id"] / key
    frames = info["frames"][:limit]
    with lock_folder(ROOT):
        save_json(cache / "provenance.json", provenance)
        pending = []
        for f in frames:
            path = cache / "observations" / (Path(f["image"]).stem + ".json")
            if not path.exists():
                pending.append((f, path))
        print(f"{cache} - {len(pending)} of {len(frames)} frames pending", flush=True)
        if pending:
            with (broadcast.Broadcast if stream else Film)(info) as film:
                detector = (broadcast.BroadcastDetectors if stream else Detectors)(device)
                for f, path in pending:
                    image = cv2.imread(str(batch / "images" / f["image"]))
                    if image is None:
                        raise ValueError(f"Cannot read {f['image']}")
                    if stream:
                        result = detector.observe(film, image, f["frame_index"])
                    else:
                        result = observe(film, detector, image, f["frame_index"])
                    save_json(path, result)
                    print(f"{path.stem} - {len(result['people'])} candidates", flush=True)
    return cache


def load_observations(cache, info, fingerprint):
    provenance = json.loads((cache / "provenance.json").read_text("utf-8"))
    if provenance["input_sha256"] != fingerprint:
        raise ValueError("The source changed since detection")
    results = {}
    for f in info["frames"]:
        stem = Path(f["image"]).stem
        path = cache / "observations" / (stem + ".json")
        if not path.exists():
            raise ValueError("Finish the whole batch without --limit before exporting")
        results[stem] = json.loads(path.read_text("utf-8"))
    return results, provenance


def draft_hash(proposals, labels, provenance):
    data = json.dumps([proposals, labels, provenance], sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def draft_yaml(batch, info):
    if info["group_id"] in broadcast.PROFILES:
        return b"train: images\nval: images\nnc: 3\nnames: [player, referee, basketball]\n"
    return (batch / "data.yaml").read_bytes()


def export(batch, cache, *, context=False):
    """Publish an immutable draft. Human review lives beside it, never in the source."""
    info, fingerprint = source(batch)
    records, provenance = load_observations(cache, info, fingerprint)
    stream = info["group_id"] in broadcast.PROFILES
    if stream and context:
        raise ValueError("The panorama scene prompt does not apply to the broadcast")
    if context:
        from tracking.autolabel.context import DIGEST, PROMPT, enrich

        enrich(batch, cache, records)
        provenance["context"] = {
            "model": DIGEST,
            "prompt": hashlib.sha256(PROMPT.encode()).hexdigest(),
        }
    prelabel = {**provenance, "status": "pseudo-label", "draft_version": DRAFT_VERSION}
    if stream:
        prelabel["person_selection"] = "one-to-one-v2"
    check_uniforms = info["group_id"] == acc.GROUP
    if check_uniforms:
        prelabel["visual_policy"] = acc.POLICY
    repeated = {} if stream else repeated_positions(records)
    width, height = info["video"]["width"], info["video"]["height"]
    counts, changes = Counter(), Counter()
    proposals, labels, order = [], {}, []
    for stem, record in records.items():
        original = batch / "labels" / (stem + ".txt")
        before = read_yolo_labels(original, width, height)
        if stream:
            if np.any(before[:, 0] > 1):
                raise ValueError("Unexpected ball in a two-class source")
            court = None
            if check_uniforms:
                image = cv2.imread(str(batch / "images" / (stem + ".jpg")))
                if image is None or image.shape[:2] != (height, width):
                    raise ValueError(f"Cannot check uniforms and ball in {stem}")
                court = acc.Court(image)
            kept, excluded = broadcast.select_people(record, before, court=court)
            ball, hint = broadcast.select_ball(record, broadcast.PROFILES[info["group_id"]], court=court)
            if check_uniforms:
                counts.update("excluded_" + box["reason"] for box in excluded)
                counts["uniform_changes"] += sum("uniform_change" in b["flags"] for b in kept)
            details = {"ball_hint": hint, "offsets": sorted(map(int, record["balls"]))}
            counts.update(
                ball_hints=int(hint is not None), ball_missing=int(ball is None and hint is None)
            )
        else:
            votes = [repeated[stem, i] for i in range(len(record["people"]))]
            kept, excluded = select(record, votes)
            details = {"registration": record["registration"]}
        after = [[b["cls"], *b["xyxy"]] for b in kept]
        changes.update(compare(before, after))
        players = sum(row[0] == 0 for row in after)
        refs = len(after) - players
        counts.update(
            frames=1,
            players=players,
            referees=refs,
            over_ten=int(players > 10),
            no_referee=int(refs == 0),
        )
        if stream and ball is not None:
            kept.append(ball)
            after.append([2, *ball["xyxy"]])
        lines = boxes_to_yolo_lines(np.asarray(after), width, height)
        if len(lines) != len(kept):
            raise ValueError(f"Invalid candidate coordinates in {stem}")
        # Existing ball coordinates and even their rounding stay untouched.
        lines.extend(
            line
            for line in original.read_text("utf-8").splitlines()
            if line.strip() and line.split()[0] == "2"
        )
        labels[stem] = "".join(line + "\n" for line in lines)
        counts["basketballs"] += len(lines) - players - refs
        proposals.append(
            {
                "image": stem + ".jpg",
                "boxes": kept,
                "excluded": excluded,
                **details,
            }
        )
        priority = (refs == 0) * 2 + sum(bool(b["flags"]) for b in kept)
        if stream:
            # Tight framing frequently crops out half the players. Start with a
            # clear measured ball, then low-score boxes, hints, and missing balls.
            priority -= 20 * (bool(ball["flags"]) if ball else 2 if hint else 3)
        else:
            priority += abs(players - 10)
        order.append((-priority, stem))
    if source(batch)[1] != fingerprint:
        raise ValueError("The source changed during export")
    digest = draft_hash(proposals, labels, prelabel)
    out = cache / f"draft-{DRAFT_VERSION}-{digest[:12]}"
    if (out / "batch.json").is_file():
        validate_draft(batch, out)
        return out
    (out / "labels").mkdir(parents=True, exist_ok=True)
    for stem, text in labels.items():
        (out / "labels" / (stem + ".txt")).write_text(text, encoding="utf-8")
    (out / "prelabels.jsonl").write_text(
        "".join(json.dumps(record, allow_nan=False) + "\n" for record in proposals), "utf-8"
    )
    (out / "review.csv").write_text(
        "image\n" + "".join(f"{s}.jpg\n" for _, s in sorted(order)), "utf-8"
    )
    (out / "data.yaml").write_bytes(draft_yaml(batch, info))
    save_json(
        out / "summary.json",
        {"counts": dict(counts), "vs_original": dict(changes), "status": "pseudo-label"},
    )
    save_json(
        out / "batch.json",
        {
            "kind": "automatic_draft",
            "group_id": info["group_id"],
            "video": info["video"],
            "frames": info["frames"],
            "draft_sha256": digest,
            "prelabel": prelabel,
        },
    )
    return out


def validate_draft(batch, out):
    """Only use the explicit source images. No filenames from a draft can redirect the UI."""
    info, fingerprint = source(batch)
    draft = json.loads((out / "batch.json").read_text("utf-8"))
    if (
        out.resolve() == batch.resolve()
        or draft.get("kind") != "automatic_draft"
        or draft["prelabel"]["status"] != "pseudo-label"
        or draft["prelabel"]["input_sha256"] != fingerprint
        or any(draft[k] != info[k] for k in ("frames", "group_id", "video"))
        or (out / "data.yaml").read_bytes() != draft_yaml(batch, info)
    ):
        raise ValueError("Draft and original batch do not match")
    proposals = [
        json.loads(line) for line in (out / "prelabels.jsonl").read_text("utf-8").splitlines()
    ]
    labels = {
        Path(f["image"]).stem: (out / "labels" / (Path(f["image"]).stem + ".txt")).read_text(
            "utf-8"
        )
        for f in info["frames"]
    }
    digest = draft_hash(proposals, labels, draft["prelabel"])
    if digest != draft["draft_sha256"]:
        raise ValueError("The automatic draft has been edited. Use the original draft.")
    return digest
