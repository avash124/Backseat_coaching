"""Compact positions for the browser's top-down court (schema "topdown-1").

The browser loads this file whole and draws the dots of the moment nearest
``video.currentTime``. trajectories.json holds one list per track; this turns them into one
list per moment and keeps only what drawing needs:

    {"schema_version": "topdown-1",
     "court":  CourtDimensions (tracking/schemas.py),
     "tracks": {"<track_id>": {"role": "player" | "referee" | "unknown"}},
     "t":      [seconds, ascending, rounded to ms],
     "mapped": [1 | 0 per t],
     "gaps":   [[start_s, end_s, reason], ...],
     "dots":   [per t: [[track_id, x, y, observed (1|0)], ...]]}

``x, y`` are integers, tenths of a foot in court feet (court_model.py: origin at center court,
the far sideline at positive y). Rows are ordered by track. The contract is fixed: the frontend
parses exactly this, so change it only together with lib/topdown.ts.

Stored gzip-compressed, like overlay.py's file.
"""

import gzip
import json
from pathlib import Path

import numpy as np

TOPDOWN_SCHEMA_VERSION = "topdown-1"
_SEPARATORS = (",", ":")
_TRACKS_MARKER = ', "tracks": ['  # ends the first line of trajectories.py's file


def _read(path: Path) -> tuple[dict, dict[int, str], np.ndarray]:
    """Header, roles, and one row [step, track_id, x, y, observed] per dot, by step and track."""
    roles, dots = {}, [np.zeros((0, 5), dtype=np.int32)]
    with Path(path).open(encoding="utf-8") as handle:
        header = json.loads(handle.readline().rstrip("\n").removesuffix(_TRACKS_MARKER) + "}")
        for line in handle:
            line = line.strip().rstrip(",")
            if line in ("", "]}"):
                continue
            track = json.loads(line)
            roles[track["track_id"]] = track["role"]
            xy = np.array([track["x_ft"], track["y_ft"]], dtype=float)  # None becomes NaN
            present = np.flatnonzero(np.isfinite(xy[0]))
            rows = np.empty((len(present), 5), dtype=np.int32)
            rows[:, 0] = track["start"] + present
            rows[:, 1] = track["track_id"]
            rows[:, 2:4] = np.rint(xy[:, present].T * 10)
            rows[:, 4] = np.array(track["observed"])[present]
            dots.append(rows)
    table = np.concatenate(dots)
    return header, roles, table[np.lexsort((table[:, 1], table[:, 0]))]


def write_topdown(trajectories: Path, output: Path) -> dict:
    """Turn trajectories.json into the gzipped topdown-1 file; return sizes and coverage."""
    header, roles, dots = _read(trajectories)
    t, mapped = header["t"], header["mapped"]
    head = {
        "schema_version": TOPDOWN_SCHEMA_VERSION,
        "court": header["court"],
        "tracks": {str(track_id): {"role": roles[track_id]} for track_id in sorted(roles)},
        "t": [round(value, 3) for value in t],
        "mapped": [int(value) for value in mapped],
        "gaps": [
            [round(gap["start_s"], 3), round(gap["end_s"], 3), gap["reason"]]
            for gap in header["gaps"]
        ],
    }
    ends = np.searchsorted(dots[:, 0], np.arange(len(t)), side="right").tolist()
    raw_bytes = 0
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # No file name and time in the header: identical trajectories give identical bytes.
    with output.open("wb") as file, gzip.GzipFile("", "wb", 9, file, mtime=0) as handle:

        def write(text: str):
            nonlocal raw_bytes
            data = text.encode()
            raw_bytes += len(data)
            handle.write(data)

        write(json.dumps(head, separators=_SEPARATORS, allow_nan=False)[:-1] + ',"dots":[')
        for step, (start, end) in enumerate(zip([0, *ends], ends)):
            rows = json.dumps(dots[start:end, 1:].tolist(), separators=_SEPARATORS)
            write("," + rows if step else rows)
        write("]}")
    return {
        "steps": len(t),
        "dots": len(dots),
        "tracks": len(roles),
        "raw_bytes": raw_bytes,
        "written_bytes": output.stat().st_size,
        "mapped_fraction": sum(mapped) / len(mapped) if mapped else 0.0,
        "gaps": header["gaps"],
        "length_ft": header["court"]["length_ft"],
    }
