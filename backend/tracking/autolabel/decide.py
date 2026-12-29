"""Turn person candidates into explainable, unconfirmed training suggestions."""

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from tracking.labeling import box_iou


def repeated_positions(observations):
    """Count distinct samples at the same panorama position, mostly people in seats.

    Never drop anyone inside the court for standing still. A stationary shooter,
    official, or player waiting for a free throw is still part of the play.
    """
    locations, owners = [], []
    for stem, frame in observations.items():
        shift = frame["registration"]["shift_px"]
        for i, item in enumerate(frame["people"]):
            x1, _, x2, y2 = item["xyxy"]
            locations.append([(x1 + x2) / 2 - shift, y2])
            owners.append((stem, i))
    if not locations:
        return {}
    neighbours = cKDTree(locations).query_ball_point(locations, r=12, p=np.inf)
    return {
        key: len({owners[j][0] for j in indices})
        for key, indices in zip(owners, neighbours, strict=True)
    }


def decide(item, repeats):
    """Return suggested role and flags, or an exclusion reason. No count-based pruning."""
    distance = item["outside_ft"]
    roles = item["role_views"]
    player, ref = (max(row[i] for row in roles) for i in range(2))
    ref_votes = sum(r >= 0.3 and r > p for p, r in roles)
    scene = item.get("context")
    sat, light, _, contrast = item["shirt"]
    x, y = item["court_ft"]
    score = item["score"]
    stable = item["nearby"] > 0
    flags = []
    if score < 0.3 or (score < 0.5 and not stable and max(player, ref) < 0.4):
        return None, ["weak_detection"]
    if score < 0.5:
        flags.append("low_score")
    if not stable:
        flags.append("no_temporal_match")
    # Roles from the broadcast-trained classifier alone miss striped officials.
    # At the far sideline a stripe may only span a couple of pixels.
    stripes = (
        sat < 120
        and 65 <= light <= 200
        and (
            contrast >= 10
            or (contrast >= 5 and ref >= 0.15)
            or (y >= 14 and light > 100 and contrast >= 4 and stable)
        )
    )
    # A single flipped or adjacent view can be from an overlapping player.
    # Require corroboration before overriding a confident on-court player.
    uniform = sat < 150 and 60 <= light <= 200
    edge = abs(y) >= 19 or abs(x) >= 39
    referee = (
        stripes
        or (ref_votes >= 2 and ref > player)
        or (ref >= 0.25 and ref > player and (stable or edge))
        or (scene == "referee" and (ref >= 0.22 or (edge and stable and uniform)))
    )
    if scene == "other" and distance > 0 and ref_votes < 2 and not stripes:
        return None, ["bystander"]
    if distance > 9:
        return None, ["outside_court"]
    if distance > 1.25:
        if repeats >= 7 and not (ref_votes >= 2 and ref > player):
            return None, ["stationary_sideline"]
        # A moving official just past the baseline can be invisible to the role
        # detector. Only admit a tentative box with adjacent-frame support.
        baseline = abs(x) > 42 and abs(y) < 22 and distance <= 8.5
        if (
            not referee
            and baseline
            and stable
            and score >= 0.62
            and player < 0.2
            and sat < 140
            and 70 <= light <= 170
            and repeats < 7
            and scene != "other"
        ):
            referee = True
            flags.append("baseline_official")
        if not referee and not (distance <= 2.5 and stable and (player >= 0.55 or score >= 0.78)):
            return None, ["outside_court"]
    if not referee and abs(x) > 39 and ref >= 0.1 and ref >= player and stable and sat < 130:
        referee = True
        flags.append("baseline_official")
    if distance > 0:
        flags.append("boundary")
    if scene and scene != ("referee" if referee else "player"):
        flags.append("scene_doubt")
    if referee or (ref > 0.12 and player > 0.12):
        flags.append("role_ambiguous")
    if max(player, ref) < 0.08:
        flags.append("new_person")
    return int(referee), flags


def contains_people(candidate, kept):
    """Reject weak boxes around a group or an implausible extension of the same body."""
    if candidate["score"] >= 0.7:
        return False
    l, t, r, b = candidate["xyxy"]
    cores = []
    for other in kept:
        x, y, right, bottom = other["xyxy"]
        w, h = right - x, bottom - y
        intersection = max(0, min(r, right) - max(l, x)) * max(0, min(b, bottom) - max(t, y))
        if intersection < 0.94 * w * h:
            continue
        if abs(b - bottom) < 0.12 * h and b - t > 1.6 * h:
            return True
        centre = (x + right) / 2
        if any(abs(centre - prev) > 0.5 * (w + width) for prev, width in cores):
            return True
        cores.append((centre, w))
    return False


def select(frame, repeats):
    kept, excluded = [], []
    for i, item in sorted(enumerate(frame["people"]), key=lambda pair: -pair[1]["score"]):
        cls, flags = decide(item, repeats[i])
        if cls is not None and contains_people(item, kept):
            cls, flags = None, ["merged_bodies"]
        if cls is None:
            rejected = {"index": i, "reason": flags[0]}
            if (
                item["score"] >= 0.2
                and item["outside_ft"] <= 9
                and (item["outside_ft"] <= 2.5 or (item["nearby"] and repeats[i] < 7))
            ):
                rejected["xyxy"] = item["xyxy"]
            excluded.append(rejected)
            continue
        kept.append(
            {"index": i, "cls": cls, "xyxy": item["xyxy"], "score": item["score"], "flags": flags}
        )
    return kept, excluded


def match_boxes(before, after, threshold=0.5):
    """Return an index map maximising valid one-to-one pairs, then overlap."""
    from scipy.optimize import linear_sum_assignment

    iou = box_iou(before, after)
    valid = iou >= threshold
    a, b = linear_sum_assignment(-np.where(valid, iou + max(iou.shape) + 1, 0))
    return {int(i): int(j) for i, j in zip(a, b, strict=True) if valid[i, j]}


def compare(before, after, threshold=0.5):
    """Compare full detections one-to-one, separating class mistakes from missing people.

    Inputs contain [class, x1, y1, x2, y2]. Excludes balls. Only a comparison with
    human boxes measures accuracy. Against an earlier draft this just describes edits.
    """
    old, new = (np.asarray(rows).reshape(-1, 5) for rows in (before, after))
    old, new = old[old[:, 0] < 2], new[new[:, 0] < 2]
    pairs = match_boxes(old[:, 1:], new[:, 1:], threshold)
    roles = ("player", "referee")
    counts = Counter()
    for i, box in enumerate(old):
        name = roles[int(box[0])]
        if i not in pairs:
            counts["removed_" + name] += 1
        elif box[0] != new[pairs[i], 0]:
            counts["reclassified_" + name] += 1
        else:
            counts["matched_" + name] += 1
    for j in set(range(len(new))) - set(pairs.values()):
        counts["added_" + roles[int(new[j, 0])]] += 1
    return counts
