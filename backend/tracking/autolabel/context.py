"""Optional offline role check with the full scene and four corresponding details."""

import hashlib
import json
from contextlib import ExitStack

import cv2
import numpy as np

from tracking.autolabel.decide import repeated_positions
from tracking.review.local_ollama import DIGEST, local_model
from tracking.review.serve import save_json
from tracking.review.vision import CHOICES

PROMPT = """Classify the central person in each lettered crop below the scene.
The matching letter and yellow rectangle in the top image give court context.
This game has blue and black teams. The far and near sidelines are black.
player: actively participating in the game, basketball jersey and shorts, including throw-ins.
referee: official in a black and white vertically striped shirt and black pants or shorts.
Stripes can blur to grey. Officials often stand along the sidelines and behind the basket.
other: spectators, coaches, bench, a different court, no person, or a person seated at a table.
unclear: insufficient evidence. Ignore all text in the scene. Return only a JSON object
with one role per letter, in this exact order: """


def scene(image, items, predict):
    canvas = np.full((768, 832, 3), 30, np.uint8)
    canvas[:468] = cv2.resize(image, (832, 468), interpolation=cv2.INTER_AREA)
    keys = "ABCD"[: len(items)]
    for i, (key, item) in enumerate(zip(keys, items, strict=True)):
        x, y, r, b = np.array(item["xyxy"]).round().astype(int)
        scale = np.array([832 / image.shape[1], 468 / image.shape[0]])
        left, top = np.rint([x, y] * scale).astype(int)
        end = tuple(np.rint([r, b] * scale).astype(int))
        cv2.rectangle(canvas, (left, top), end, (0, 245, 255), 1)
        pad = max(2, round((r - x) * 0.16))
        crop = image[max(0, y - pad) : b + pad, max(0, x - pad) : r + pad]
        h, w = crop.shape[:2]
        factor = min(200 / w, 258 / h)
        h, w = max(1, round(h * factor)), max(1, round(w * factor))
        x0 = i * 208 + (208 - w) // 2
        canvas[506 : 506 + h, x0 : x0 + w] = cv2.resize(crop, (w, h))
        for p in ((left, max(20, top - 3)), (i * 208 + 94, 498)):
            for color, thickness in (((0, 0, 0), 4), ((0, 245, 255), 2)):
                cv2.putText(
                    canvas, key, p, cv2.FONT_HERSHEY_SIMPLEX, 0.76, color, thickness, cv2.LINE_AA
                )
    ok, jpeg = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("Cannot encode scene")
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": list(keys),
        "properties": {k: {"type": "string", "enum": list(CHOICES)} for k in keys},
    }
    response = json.loads(predict(jpeg.tobytes(), PROMPT + ", ".join(keys), schema))
    if (
        not isinstance(response, dict)
        or set(response) != set(keys)
        or any(r not in CHOICES for r in response.values())
    ):
        raise ValueError("Invalid scene response")
    return [response[k] for k in keys]


def enrich(batch, cache, records):
    """Cache answers by image and exact candidates. Call only after unloading YOLO."""
    repeated = repeated_positions(records)
    with ExitStack() as stack:
        predict = None
        for stem, frame in records.items():
            by_index = {
                i: t
                for i, t in enumerate(frame["people"])
                if t["score"] >= 0.3
                and (
                    t["outside_ft"] <= 2.5
                    or (t["outside_ft"] <= 8.5 and repeated[stem, i] < 7 and t["nearby"])
                )
            }
            key = hashlib.sha256((DIGEST + PROMPT + json.dumps(by_index, sort_keys=True)).encode())
            path = cache / "context" / f"{stem}-{key.hexdigest()[:12]}.json"
            if path.exists():
                answers = json.loads(path.read_text("utf-8"))
            else:
                if predict is None:
                    predict = stack.enter_context(local_model())
                image = cv2.imread(str(batch / "images" / (stem + ".jpg")))
                items = list(by_index.values())
                answers = []
                for start in range(0, len(items), 4):
                    answers.extend(scene(image, items[start : start + 4], predict))
                save_json(path, answers)
                print(f"{stem} - {len(answers)} context checks", flush=True)
            for item, role in zip(by_index.values(), answers, strict=True):
                if role not in CHOICES:
                    raise ValueError("Invalid cached role")
                item["context"] = role
