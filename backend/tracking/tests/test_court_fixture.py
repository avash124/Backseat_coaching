"""The website draws the court with its own copy of court_model.py (frontend lib/court.ts). Both
are tested against one fixture, so neither can change alone. After changing court_model.py, run
``python -m tracking.tests.test_court_fixture`` in backend/ and make lib/court.test.ts pass again.
"""

import json
from pathlib import Path

from tracking.court_model import SPECS, court_spec

FIXTURE = Path(__file__).parents[3] / "frontend" / "next-up" / "lib" / "fixtures" / "court.json"
# Standard floors, an old short gym and one with a length of its own.
LENGTHS_FT = (74.0, 84.0, 85.75, 94.0)


def _round(value):
    if isinstance(value, float):
        return round(value, 6) + 0.0  # + 0.0 makes a -0.0 plain
    if isinstance(value, (list, tuple)):
        return [_round(item) for item in value]
    if isinstance(value, dict):
        return {key: _round(item) for key, item in value.items()}
    return value


def _line(line) -> dict:
    keys = ("p0", "p1") if line.kind == "segment" else ("center", "radius", "theta0", "theta1")
    return {"name": line.name, "kind": line.kind, **{key: getattr(line, key) for key in keys}}


def expected() -> dict:
    specs = [court_spec(level, length) for level in SPECS for length in LENGTHS_FT]
    return _round(
        {
            "standard": {level: spec.to_dict() for level, spec in SPECS.items()},
            "courts": [
                {
                    "spec": spec.to_dict(),
                    "landmarks": spec.landmarks(),
                    "lines": [_line(line) for line in spec.lines()],
                }
                for spec in specs
            ],
        }
    )


def test_the_websites_court_fixture_is_up_to_date():
    assert json.loads(FIXTURE.read_text(encoding="utf-8")) == expected()


if __name__ == "__main__":
    FIXTURE.write_text(json.dumps(expected()) + "\n", encoding="utf-8", newline="\n")
