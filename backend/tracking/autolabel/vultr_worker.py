"""Standalone zipapp entry point on a user-supplied GPU. No training footage paths."""

import json
import shutil
import sys
import zipfile


def check(teacher):
    import torch
    from huggingface_hub import constants, get_hf_file_metadata, hf_hub_url
    from transformers import Qwen3VLForConditionalGeneration, Sam3Model, Sam3Processor

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with BF16 support is required")
    free, _ = torch.cuda.mem_get_info(0)
    if free < 72 * 2**30:
        raise RuntimeError("Use an idle GPU with at least 72 GiB free for the BF16 pilot")
    cache = constants.HF_HUB_CACHE
    from pathlib import Path

    Path(cache).mkdir(exist_ok=True, parents=True)
    for name, revision in (teacher.SAM, teacher.QWEN):
        get_hf_file_metadata(hf_hub_url(name, filename="config.json", revision=revision))
    return {
        "gpu": torch.cuda.get_device_name(0),
        "free_GiB": round(free / 2**30, 1),
        "cache_free_GiB": round(shutil.disk_usage(cache).free / 2**30, 1),
        "imports": [
            c.__name__ for c in (Qwen3VLForConditionalGeneration, Sam3Model, Sam3Processor)
        ],
    }


def main():
    import public_teacher as teacher

    with zipfile.ZipFile(sys.argv[0]) as archive:
        if "frames/00.jpg" in archive.namelist():
            images = [archive.read(f"frames/{i:02}.jpg") for i in range(20)]
            teacher.verify_sample(images)
        else:
            images = None
    info = check(teacher)
    result = {
        "device": info,
        "sample": teacher.SAMPLE_SHA256,
        "sam": teacher.SAM,
        "qwen": teacher.QWEN,
    }
    if images is not None:
        result["predictions"] = teacher.run(images)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
