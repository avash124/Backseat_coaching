"""Offline check by default. Optional fixed public pilot over SSH on an existing Vultr GPU."""

import argparse
import hashlib
import io
import json
import re
import shlex
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

from tracking.autolabel import pilot, teacher, vultr_worker
from tracking.autolabel.batch import ROOT
from tracking.autolabel.quality import measure
from tracking.review.serve import lock_folder, save_json

# Only fixed commands reach the host. Images and code travel on stdin, no checkout,
# SSH keys, Hugging Face tokens, user paths, or reference annotations in the zip.
RUNNER = """import sys, tempfile, subprocess, pathlib
with tempfile.TemporaryDirectory() as temp:
    app=pathlib.Path(temp)/'pilot.pyz'
    app.write_bytes(sys.stdin.buffer.read())
    sys.exit(subprocess.call([sys.executable, str(app)],cwd=temp))
"""


def package(images=None):
    if images is not None:
        teacher.verify_sample(images)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for filename, module in (("__main__.py", vultr_worker), ("public_teacher.py", teacher)):
            z.writestr(zipfile.ZipInfo(filename), Path(module.__file__).read_bytes())
        for i, data in enumerate(images or []):
            z.writestr(zipfile.ZipInfo(f"frames/{i:02}.jpg"), data)
    return buf.getvalue()


def execute(host, images=None):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", host):
        raise ValueError("Use an SSH config alias with no username or options")
    payload = package(images)
    command = "~/nextup-vision/bin/python -c " + shlex.quote(RUNNER)
    completed = subprocess.run(
        [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ForwardAgent=no",
            "-o",
            "ConnectTimeout=15",
            host,
            command,
        ],
        input=payload,
        stdout=subprocess.PIPE,
        timeout=3600,
        check=True,
    )
    result = json.loads(completed.stdout)
    if (
        result["sample"] != teacher.SAMPLE_SHA256
        or result["sam"] != list(teacher.SAM)
        or result["qwen"] != list(teacher.QWEN)
    ):
        raise ValueError("Unexpected remote models or sample")
    return result


def report(truth, predictions):
    scores = pilot.score(truth, predictions)
    counts = Counter()
    for ref, rows in zip(truth, predictions, strict=True):
        found = [
            [teacher.ROLES.index(b["role"]), *b["xyxy"]]
            for b in rows
            if b["role"] in teacher.ROLES[:2]
        ]
        counts.update(measure(ref, found))
    scores["overlapping_players"] = {
        "hits": counts["crowded_hits"],
        "actual": counts["crowded_actual"],
    }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--check-host",
        metavar="SSH_ALIAS",
        help="Send code only to test an existing GPU and model access",
    )
    modes.add_argument(
        "--run-public-pilot",
        metavar="SSH_ALIAS",
        help="Run the 20-image public sample on an existing paid GPU",
    )
    args = parser.parse_args()
    if args.check_host:
        print(json.dumps(execute(args.check_host)["device"], indent=2))
        return
    images, truth = pilot.sample()
    payload = package(images)
    digest = hashlib.sha256(payload).hexdigest()
    folder = ROOT / "public" / teacher.SAMPLE_SHA256[:12]
    path = folder / ("vultr-" + digest[:16] + ".json")
    print(f"Verified {len(images)} public images. Job {digest[:16]}.")
    baseline = folder / "players-v1.json"
    if baseline.exists():
        local = json.loads(baseline.read_text("utf-8"))
        if local["sample"] == teacher.SAMPLE_SHA256:
            print("Local baseline", json.dumps(report(truth, local["predictions"]), indent=2))
    if not args.run_public_pilot:
        print("Offline check only. No connection or provisioning.")
        return
    with lock_folder(ROOT):
        if path.exists():
            result = json.loads(path.read_text("utf-8"))
        else:
            result = execute(args.run_public_pilot, images)
            result["summary"] = report(truth, result["predictions"])
            save_json(path, result)
        print("Remote pilot", json.dumps(report(truth, result["predictions"]), indent=2))
        print(f"Cached at {path}. The instance remains billable until destroyed.")


if __name__ == "__main__":
    main()
