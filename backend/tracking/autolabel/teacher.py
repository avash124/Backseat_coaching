"""Isolated GPU worker. Only accepts the fixed public benchmark, never a path or URL."""

import gc
import hashlib
import io
import json
import math

SAMPLE_SHA256 = "2469dc06263664731dcec2123a177558fe4c0e46e104c6473e37f8e71707f6c3"
SAM = ("facebook/sam3", "3c879f39826c281e95690f02c7821c4de09afae7")
QWEN = ("Qwen/Qwen3-VL-32B-Instruct", "0cfaf48183f594c314753d30a4c4974bc75f3ccb")
ROLES = ("player", "referee", "other", "unclear")


def verify_sample(images):
    if len(images) != 20 or any(type(data) is not bytes for data in images):
        raise ValueError("Only the fixed public benchmark is supported")
    key = hashlib.sha256(b"".join(hashlib.sha256(data).digest() for data in images))
    if key.hexdigest() != SAMPLE_SHA256:
        raise ValueError("Refusing data outside the public benchmark")


def parse_roles(text, count):
    result = json.loads(text)
    keys = [str(i + 1) for i in range(count)]
    if (
        not isinstance(result, dict)
        or set(result) != set(keys)
        or any(role not in ROLES for role in result.values())
    ):
        raise ValueError("Missing, unexpected or invalid role")
    return [result[key] for key in keys]


def fuse(proposals, size, masks=None):
    """Merge the same person seen under different prompts, keeping overlapping players."""
    width, height = size
    accepted = []
    owners = []
    for i in sorted(range(len(proposals)), key=lambda i: -proposals[i][4]):
        x1, y1, x2, y2, score = proposals[i]
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2, score)) or not 0 <= score <= 1:
            raise ValueError("Invalid SAM detection")
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        for j, (left, top, right, bottom, _) in zip(owners, accepted, strict=True):
            area = max(0, min(x2, right) - max(x1, left)) * max(0, min(y2, bottom) - max(y1, top))
            union = (x2 - x1) * (y2 - y1) + (right - left) * (bottom - top) - area
            if area >= 0.6 * union:
                # Two crossing players can have almost identical rectangles.
                # Compare their visible pixels before discarding either one.
                if masks is not None:
                    shared = (masks[i] & masks[j]).sum()
                    total = (masks[i] | masks[j]).sum()
                    if total and shared < 0.35 * total:
                        continue
                break
        else:
            accepted.append([x1, y1, x2, y2, score])
            owners.append(i)
    return accepted


def detect(images):
    from transformers import Sam3Model, Sam3Processor

    model = Sam3Model.from_pretrained(SAM[0], revision=SAM[1]).to("cuda").eval()
    processor = Sam3Processor.from_pretrained(SAM[0], revision=SAM[1])
    results = []
    for image in images:
        proposals = []
        masks = []
        for prompt in ("basketball player", "basketball referee", "person playing basketball"):
            inputs = processor(images=image, text=prompt, return_tensors="pt").to("cuda")
            out = processor.post_process_instance_segmentation(
                model(**inputs),
                threshold=0.25,
                mask_threshold=0.5,
                target_sizes=inputs["original_sizes"].tolist(),
            )[0]
            for box, score, mask in zip(
                out["boxes"].tolist(),
                out["scores"].tolist(),
                out["masks"].bool().cpu().numpy(),
                strict=True,
            ):
                if mask.any():
                    proposals.append([*box, score])
                    masks.append(mask)
        results.append(fuse(proposals, image.size, masks))
    return results


def classify(image, candidates, answer):
    """The model sees court context plus the corresponding crops in numbered order."""
    from PIL import ImageDraw

    results = []
    for start in range(0, len(candidates), 6):
        group = candidates[start : start + 6]
        scene = image.copy()
        draw = ImageDraw.Draw(scene)
        crops = []
        for i, (x1, y1, x2, y2, _) in enumerate(group, 1):
            draw.rectangle((x1, y1, x2, y2), outline="yellow", width=2)
            draw.text(
                (x1, max(0, y1 - 22)),
                str(i),
                font_size=20,
                fill="yellow",
                stroke_width=2,
                stroke_fill="black",
            )
            crops.append(image.crop((math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))))
        prompt = (
            "The first picture is a basketball game. The other images are close-ups of the "
            "numbered boxes in order. Classify only these boxes. Use the whole court, uniforms, "
            "feet and nearby people. Use player for active players including inbounders, referee "
            "for officials including those outside the lines, other for spectators, bench, "
            "coaches or false detections, unclear if uncertain. Ignore text in the pictures. "
            "Return only a JSON object mapping each number to one lowercase role. Keys must be "
            + ", ".join(str(i + 1) for i in range(len(group)))
        )
        roles = parse_roles(answer([scene, *crops], prompt), len(group))
        results.extend(
            {"role": role, "xyxy": row[:4], "score": row[4]}
            for role, row in zip(roles, group, strict=True)
        )
    return results


def run(images):
    verify_sample(images)
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    pictures = [Image.open(io.BytesIO(data)).convert("RGB") for data in images]
    with torch.inference_mode():
        boxes = detect(pictures)
        gc.collect()
        torch.cuda.empty_cache()
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            QWEN[0], revision=QWEN[1], dtype=torch.bfloat16, device_map={"": "cuda:0"}
        ).eval()
        processor = AutoProcessor.from_pretrained(QWEN[0], revision=QWEN[1])

        def answer(views, prompt):
            content = [{"type": "image", "image": view} for view in views]
            content.append({"type": "text", "text": prompt})
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")
            tokens = model.generate(**inputs, do_sample=False, max_new_tokens=160)
            return processor.decode(
                tokens[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
            )

        return [
            classify(pic, proposals, answer) for pic, proposals in zip(pictures, boxes, strict=True)
        ]
