"""The names of the points on a court that a coach can click.

They repeat CourtSpec.landmarks() in tracking/court_model.py, because this service's image has no
`tracking` package. tests/test_courts.py fails if the two drift apart.
"""

_CENTER = {
    "center",
    "halfcourt_near",
    "halfcourt_far",
    "center_circle_near",
    "center_circle_far",
    "center_circle_left",
    "center_circle_right",
}
_BOTH_ENDS = {f"{end}_{name}" for end in ("left", "right") for name in ("ft_circle_top", "three_top")}


def _four(name: str) -> set[str]:
    return {f"{end}_{name}_{side}" for end in ("left", "right") for side in ("near", "far")}


_HIGH_SCHOOL = (
    _CENTER
    | _BOTH_ENDS
    | _four("corner")
    | _four("lane_baseline")
    | _four("elbow")
    | _four("three_baseline")
    | _four("hash28")
)
# In high school the arc runs into the straight line without a corner that could be clicked.
_WITH_CORNERS = _HIGH_SCHOOL | _four("three_join")

LANDMARKS: dict[str, set[str]] = {
    "hs": _HIGH_SCHOOL,
    "ncaa": _WITH_CORNERS,
    "nba": _WITH_CORNERS,
}
