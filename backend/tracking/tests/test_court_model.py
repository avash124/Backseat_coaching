import numpy as np
import pytest

from tracking.court_model import BASKET_ZONE_FT, SPECS, court_spec


def test_landmarks_match_the_rulebooks():
    hs, nba = SPECS["hs"], SPECS["nba"]
    lm = hs.landmarks()
    assert lm["right_corner_far"] == (42.0, 25.0)
    assert lm["right_elbow_near"] == (42.0 - 19.0, -6.0)
    assert lm["right_three_top"] == pytest.approx((42.0 - 5.25 - 19.75, 0.0))
    # NFHS: the arc is a semicircle, so its straight part ends at the basket line.
    assert hs.three_straight_ft == pytest.approx(5.25)
    assert "right_three_join_near" not in lm
    nba_lm = nba.landmarks()
    assert nba_lm["left_three_baseline_near"] == (-47.0, -22.0)
    assert nba.three_straight_ft == pytest.approx(5.25 + np.sqrt(23.75**2 - 22**2))
    assert nba_lm["right_lane_baseline_far"] == (47.0, 8.0)
    assert SPECS["ncaa"].three_radius_ft == pytest.approx(22.1458, abs=1e-3)


def test_lines_are_continuous_with_their_landmarks():
    spec = SPECS["nba"]
    lm = spec.landmarks()
    arc = spec.line("right_three_arc")
    corner = spec.line("right_three_corner_far")
    assert arc.distance(np.array([lm["right_three_join_far"]]))[0] == pytest.approx(0, abs=1e-9)
    assert corner.distance(np.array([lm["right_three_join_far"]]))[0] == pytest.approx(0, abs=1e-9)
    assert arc.distance(np.array([lm["right_three_top"]]))[0] == pytest.approx(0, abs=1e-9)
    pts, tans, names = spec.sample_lines(1.0, exclude=("center_circle",))
    assert "center_circle" not in names and len(pts) == len(tans) == len(names)
    np.testing.assert_allclose(np.linalg.norm(tans, axis=1), 1.0)


def test_normalized_space_keeps_basket_distances_and_is_continuous():
    hs, nba = SPECS["hs"], SPECS["nba"]
    # NBA is the reference court: identity.
    p = np.array([[-40.0, 3.0], [0.0, 0.0], [20.0, -24.0]])
    np.testing.assert_allclose(nba.to_reference(p), p)
    # An HS point 10 ft from the right baseline stays 10 ft from the reference baseline.
    np.testing.assert_allclose(hs.to_reference(np.array([[32.0, 0.0]])), [[37.0, 0.0]])
    # Continuous at the zone boundary and monotonic across the court.
    edge = hs.half_length - BASKET_ZONE_FT
    xs = np.linspace(-42, 42, 841)
    ref = hs.to_reference(np.column_stack((xs, np.zeros_like(xs))))[:, 0]
    assert np.all(np.diff(ref) > 0)
    below = hs.to_reference(np.array([[edge - 1e-9, 0.0]]))[0, 0]
    above = hs.to_reference(np.array([[edge + 1e-9, 0.0]]))[0, 0]
    assert below == pytest.approx(above, abs=1e-6)
    np.testing.assert_allclose(hs.from_reference(hs.to_reference(p * 0.8)), p * 0.8, atol=1e-9)
    uv = hs.to_normalized(np.array([[-42.0, -25.0], [42.0, 25.0], [0.0, 0.0]]))
    np.testing.assert_allclose(uv, [[0, 0], [1, 1], [0.5, 0.5]])


def test_custom_length_and_validation():
    long_hs = court_spec("hs", length_ft=94)
    assert long_hs.length_ft == 94 and long_hs.three_radius_ft == 19.75
    with pytest.raises(ValueError):
        court_spec("hs", length_ft=50)
    assert SPECS["hs"].contains(np.array([[42.5, 0.0], [43.5, 0.0]]), margin_ft=1).tolist() == [
        True,
        False,
    ]
