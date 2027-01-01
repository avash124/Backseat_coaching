"""Simulated players with known paths, filmed by simulated cameras."""

import json
import math

import cv2
import numpy as np
import pytest

from tracking.artifacts import tracks_writer
from tracking.calibration import (
    G_PARAMS,
    Distortion,
    PanoramaCamera,
    PlanarCamera,
    look_at_rvec,
)
from tracking.config import TrajectoryConfig
from tracking.court_model import court_spec
from tracking.registration import CourtRegistration
from tracking.schemas import (
    CourtDimensions,
    CourtGap,
    FrameTracks,
    PlayerTrack,
    RegisteredFrame,
    RegistrationArtifact,
    TrajectoriesArtifact,
    VideoMetadata,
)
from tracking.trajectories import _foot_points, compute_trajectories

SPEC = court_spec("hs", 85.75)
FPS = 30.0
FOOT_HEIGHT = TrajectoryConfig().foot_height
PERSON_FT = 6.1
# From the middle between the shoes to where a box ends, as fitted to 85 hand-read people: so far
# towards the camera on the floor, and this share of the box's height below that.
TOES_FT, SLACK = 0.3, 0.04


# ------------------------------------------------------------------------------- simulation
class PanoramaRig:
    """1080p crop out of a stitched panorama, 16 ft up and 10 ft behind the sideline."""

    width, height, frame_params = 1920, 1080, ("u0",)
    position = np.array((0.0, -SPEC.half_width - 10.0, 16.0))
    base = PanoramaCamera(
        tuple(position), look_at_rvec(position, (0.0, 0.0, 0.0)), 960.0, 960.0, 500.0
    )

    def camera(self, t):
        return self.base.with_vector(("u0",), (960.0 + 350.0 * math.sin(0.6 * t),))

    def project(self, t, floor, z):
        """Pixels of points ``z`` feet above the floor."""
        camera = self.camera(t)
        d = (np.column_stack((floor, z)) - self.position) @ camera.R.T
        across = np.hypot(d[:, 0], d[:, 2])
        return np.column_stack(
            (
                camera.u0 + camera.f * np.arctan2(d[:, 0], d[:, 2]),
                camera.v0 + camera.f * d[:, 1] / across,
            )
        )


class PlanarRig:
    """360p tripod camera, 18 ft up and 35 ft behind the sideline, that pans and zooms."""

    width, height, frame_params = 640, 360, G_PARAMS
    position = np.array((0.0, -SPEC.half_width - 35.0, 18.0))
    base = PlanarCamera(np.eye(3), Distortion.centered(640, 360))

    def _matrix(self, t):
        f = 420.0 + 60.0 * math.sin(0.4 * t)
        R = cv2.Rodrigues(
            np.array(look_at_rvec(self.position, (25.0 * math.sin(0.6 * t), 0.0, 0.0)))
        )[0]
        K = np.array([[f, 0.0, 320.0], [0.0, f, 180.0], [0.0, 0.0, 1.0]])
        return K @ np.column_stack((R, -R @ self.position))

    def camera(self, t):
        return self.base.with_G(self._matrix(t)[:, [0, 1, 3]])

    def project(self, t, floor, z):
        q = np.column_stack((floor, z, np.ones(len(floor)))) @ self._matrix(t).T
        return q[:, :2] / q[:, 2:]


def run(points, seconds, speed, accel=20.0, pause=0.0):
    """Path of a player who runs from point to point: (240 per second, 2) court feet."""
    rate = 240
    position, velocity = np.array(points[0], float), np.zeros(2)
    path, k, waited = [], 1, 0.0
    for _ in range(int(seconds * rate) + rate):
        path.append(position.copy())
        way = np.array(points[k % len(points)], float) - position
        distance = math.hypot(*way)
        if distance < 1.5:
            waited += 1 / rate
            if waited > pause:
                k, waited = k + 1, 0.0
        braking = math.sqrt(1.4 * accel * max(distance - 0.2, 0.0)) if pause else speed
        change = (way / max(distance, 1e-6) * min(speed, braking) - velocity) * 15
        velocity = velocity + change * min(1.0, accel / max(math.hypot(*change), 1e-9)) / rate
        position = position + velocity / rate
    return np.array(path)


def at(path, t):
    index = np.asarray(t) * 240
    return np.column_stack([np.interp(index, np.arange(len(path)), path[:, a]) for a in (0, 1)])


def simulate(
    folder,
    rig,
    paths,
    seconds,
    *,
    fps=FPS,
    seed=0,
    noise=0.024,
    floor_px=0.4,
    start_s=0.0,
    lift=None,
    edit=None,
    filled=None,
    lost=(),
):
    """Write tracks.json and court_registration.json as the pipeline would.

    A path is where the middle between the shoes is. The box goes down to the toes and covers the
    whole body, which leans in the stitched picture.

    Box edges get the errors measured on real film: about 2.4% of the box height, similar in
    neighboring frames, with a heavy tail. ``lift(track, t)``: feet above the floor.
    ``edit(track, t, box)`` may change a box, or drop it by returning None.
    ``filled(track, t)``: whether the box is a filled-in one. ``lost``: spans without a camera.
    """
    rng = np.random.default_rng(seed)
    times = start_s + np.arange(int(seconds * fps)) / fps
    ids = list(paths)
    keep = 0.6 ** (30 / fps)
    error = np.zeros((len(ids), 3))
    video = VideoMetadata(width=rig.width, height=rig.height, fps=fps)
    header = {
        "schema_version": "1.1",
        "video": video.model_dump(),
        "provenance": {},
        "track_info": [_info(i) for i in ids],
    }
    truth = {i: at(paths[i], times) for i in ids}
    registered = []
    with tracks_writer(folder / "tracks.json", header) as save:
        for k, t in enumerate(times):
            floor = np.array([truth[i][k] for i in ids])
            z = np.array([lift(i, t) if lift else 0.0 for i in ids])
            foot, head = rig.project(t, floor, z), rig.project(t, floor, z + PERSON_FT)
            view = rig.position[:2] - floor
            toes = floor + TOES_FT * view / np.hypot(*view.T)[:, None]
            bottom = rig.project(t, toes, z)[:, 1]
            size = foot[:, 1] - head[:, 1]
            bottom += SLACK * size
            shock = rng.normal(size=error.shape) * np.where(rng.random((len(ids), 1)) < 0.03, 3, 1)
            error = keep * error + math.sqrt(1 - keep**2) * shock
            wobble = error * (noise * size[:, None] + floor_px)
            boxes = []
            for n, i in enumerate(ids):
                left, right = sorted((foot[n, 0], head[n, 0]))
                left, right = left - 0.2 * size[n], right + 0.2 * size[n]
                top, low = head[n, 1] + wobble[n, 1], bottom[n] + wobble[n, 2]
                box = [left + wobble[n, 0], top, right + wobble[n, 0], low]
                box = edit(i, t, box) if edit else box
                if box is None:
                    continue
                box = np.clip(box, 0, [rig.width, rig.height] * 2)
                if box[2] - box[0] > 2 and box[3] - box[1] > 2:
                    boxes.append(
                        PlayerTrack(
                            track_id=i,
                            bbox_xyxy=tuple(box),
                            confidence=0.8,
                            class_id=0,
                            observed=not (filled and filled(i, t)),
                            role="player",
                        )
                    )
            save(FrameTracks(frame_index=k, timestamp_s=t, tracks=boxes))
            in_view = not any(a <= t < b for a, b in lost)
            params = tuple(rig.camera(t).vector(rig.frame_params)) if in_view else None
            registered.append(RegisteredFrame(frame_index=k, timestamp_s=t, params=params))
    (folder / "court_registration.json").write_text(
        RegistrationArtifact(
            video=video,
            provenance={},
            court=CourtDimensions(**SPEC.to_dict(), length_source="measured"),
            base_camera=rig.camera(0.0).to_dict(),
            frame_params=rig.frame_params,
            gaps=[CourtGap(start_s=a, end_s=b, reason="no_court_in_view") for a, b in lost],
            frames=registered,
        ).model_dump_json(),
        encoding="utf-8",
    )
    return video


def _info(track_id):
    return {
        "track_id": track_id,
        "role": "player",
        "role_votes": {},
        "first_frame_index": 0,
        "last_frame_index": 0,
        "observed_boxes": 1,
        "interpolated_boxes": 0,
    }


def positions(folder, video, **config):
    """Run the stage: the artifact, stats, and each track as an array over the whole grid."""
    stats = compute_trajectories(
        folder / "tracks.json",
        folder / "court_registration.json",
        folder / "trajectories.json",
        {"video": video.model_dump(), "provenance": {"test": True}},
        TrajectoryConfig(**config),
    )
    artifact = TrajectoriesArtifact.model_validate_json((folder / "trajectories.json").read_text())
    out = {}
    for track in artifact.tracks:
        xy = np.full((len(artifact.t), 2), np.nan)
        xy[track.start : track.start + len(track.x_ft)] = np.array(
            [track.x_ft, track.y_ft], float
        ).T
        out[track.track_id] = xy
    return artifact, stats, out


def distance(xy, path, t):
    return np.hypot(*(xy - at(path, np.maximum(t, 0))).T)


def raw_positions(folder):
    """The unsmoothed foot points: {track: {time: court feet}}."""
    court = CourtRegistration.load(folder / "court_registration.json")
    out = {}
    for frame in json.loads((folder / "tracks.json").read_text())["frames"]:
        camera = court.camera(frame["frame_index"])
        for track in frame["tracks"]:
            if camera is not None:
                box = np.array([track["bbox_xyxy"]])
                foot = camera.image_to_court(_foot_points(camera, box, FOOT_HEIGHT))[0]
                out.setdefault(track["track_id"], {})[round(frame["timestamp_s"], 3)] = foot
    return out


def raw_errors(folder, path, track_id=1):
    points = raw_positions(folder)[track_id]
    t = np.array(list(points))
    return distance(np.array(list(points.values())), path, t)


STILL = np.tile((8.0, 14.0), (240 * 12, 1))


# -------------------------------------------------------------------------------- foot point
@pytest.mark.parametrize("rig", [PanoramaRig(), PlanarRig()], ids=["panorama", "planar"])
def test_a_dot_is_between_the_shoes_and_not_at_the_toes(tmp_path, rig):
    spots = [(x, y) for x in (-38, -20, 0, 20, 38) for y in (-15, 0, 20)]
    paths = {i: np.tile(np.array(spot, float), (240 * 12, 1)) for i, spot in enumerate(spots)}
    video = simulate(tmp_path, rig, paths, 10, noise=0, floor_px=0)
    _, _, found = positions(tmp_path, video)
    assert len(found) == len(spots)
    error = np.array([np.nanmedian(found[i], axis=0) - spot for i, spot in enumerate(spots)])
    view = rig.position[:2] - spots
    view /= np.hypot(*view.T)[:, None]
    towards = (error * view).sum(1)
    sideways = error[:, 0] * view[:, 1] - error[:, 1] * view[:, 0]
    # Not zero: one share of the height can't be right at every distance.
    assert abs(towards.mean()) < 0.5 and np.abs(towards).max() < 0.7
    assert np.abs(sideways).max() < 0.5


# -------------------------------------------------------------------------------- smoothing
@pytest.mark.parametrize("rig", [PanoramaRig(), PlanarRig()], ids=["panorama", "planar"])
def test_follows_sprints_cuts_and_standing_players_without_lag(tmp_path, rig):
    side = SPEC.half_width - 5
    paths = {
        1: run([(-34, side), (34, side)], 12, 25, pause=0.1),
        2: run([(0, -8), (3, side)], 12, 25, pause=0.1),
        3: run([(-14, -9), (-4, 8), (8, -8), (16, 10), (4, 14)], 12, 17, accel=28),
        4: STILL,
    }
    video = simulate(tmp_path, rig, paths, 10)
    artifact, stats, found = positions(tmp_path, video)
    t = np.array(artifact.t)

    # median and 95th percentile, feet; up to 0.4 ft of it is the foot point's own error
    limits = {1: (0.7, 1.4), 2: (0.6, 1.3), 3: (0.6, 1.2), 4: (0.7, 1.1)}
    for track_id, path in paths.items():
        errors = distance(found[track_id], path, t)
        assert np.isfinite(errors).mean() > 0.8  # some leave the picture
        middle, high = np.nanpercentile(errors, [50, 95])
        assert middle < limits[track_id][0] and high < limits[track_id][1], track_id
        assert high < np.percentile(raw_errors(tmp_path, path, track_id), 95)
    for track_id in (1, 2, 3):
        shifts = np.arange(-0.2, 0.21, 0.02)
        error = [np.nanmean(distance(found[track_id], paths[track_id], t - s)) for s in shifts]
        assert abs(shifts[np.argmin(error)]) < 0.05
    assert stats["paths"] >= 4 and stats["mapped_fraction"] == 1


def test_a_jump_is_not_a_dash_across_the_court(tmp_path):
    def lift(_, t):
        up = (t - 1) % 3
        return max(0.0, 16.0 * up * (0.7 - up))  # 2 ft high, 0.7 s long

    path = run([(-10, 6), (14, 9)], 12, 12)
    video = simulate(tmp_path, PanoramaRig(), {1: path}, 12, lift=lift)
    artifact, _, found = positions(tmp_path, video)
    _, _, trusting = positions(tmp_path, video, outlier_sigmas=1e6, outlier_sigmas_up=1e6)

    t = np.array(artifact.t)
    in_air = np.array([lift(1, x) > 0.5 for x in t])
    assert raw_errors(tmp_path, path).max() > 5
    assert distance(trusting[1], path, t)[in_air].mean() > 2
    assert distance(found[1], path, t)[in_air].mean() < 1
    assert distance(found[1], path, t)[~in_air].mean() < 0.6


def test_a_box_cut_short_by_someone_in_front_is_trusted_less(tmp_path):
    def hide_legs(_, t, box):
        if 4 < t < 5.2:
            box[3] -= 0.35 * (box[3] - box[1])
        return box

    path = run([(-10, 6), (14, 9)], 12, 10)
    video = simulate(tmp_path, PanoramaRig(), {1: path}, 9, edit=hide_legs)
    artifact, _, found = positions(tmp_path, video)
    assert raw_errors(tmp_path, path).max() > 7
    assert distance(found[1], path, np.array(artifact.t)).max() < 3


def test_a_box_around_two_people_spoils_nothing_before_and_after_it(tmp_path):
    def with_someone_nearer(_, t, box):
        if 4 < t < 5.4:
            box[3] += 0.7 * (box[3] - box[1])
        return box

    path = run([(-16, 18), (10, 18)], 12, 12)
    video = simulate(tmp_path, PanoramaRig(), {1: path}, 9, edit=with_someone_nearer)
    artifact, _, found = positions(tmp_path, video)
    t = np.array(artifact.t)
    # A usual height that is too tall makes the right boxes look cut short: 3 ft off.
    assert distance(found[1], path, t)[(t < 3.5) | (t > 5.9)].max() < 1.5


# --------------------------------------------------------------------------- broken tracks
def test_a_box_swapped_for_a_moment_is_an_outlier_and_for_good_a_new_path(tmp_path):
    a, b = STILL, np.tile((-12.0, -4.0), (240 * 12, 1))

    def swapped(track_id, t):
        return (track_id == 1 and 2 < t < 2.4) or (track_id == 2 and t > 5)

    path = {
        i: np.where(np.array([swapped(i, k / 240) for k in range(len(a))])[:, None], b, a)
        for i in (1, 2)
    }
    video = simulate(tmp_path, PanoramaRig(), path, 9)
    artifact, stats, found = positions(tmp_path, video)
    t = np.array(artifact.t)

    assert distance(found[1], a, t).max() < 1.5
    switched = t > 5
    late, early = distance(found[2], b, t)[switched], distance(found[2], a, t)[~switched]
    assert np.nanmax(late) < 1.5 and np.nanmax(early) < 1.5
    # A step without a dot, so that nobody draws or measures a 27 ft dash.
    assert np.isnan(found[2][:, 0]).sum() == 1
    assert stats["paths"] == 3 and stats["outliers"] == pytest.approx(12, abs=1)


def test_short_holes_are_filled_and_long_ones_stay_open(tmp_path):
    def drop(_, t, box):
        return None if 2 < t < 2.6 or 5 < t < 6.5 else box

    path = run([(-10, 6), (14, 9)], 12, 12)
    video = simulate(tmp_path, PanoramaRig(), {1: path}, 9, edit=drop)
    artifact, stats, found = positions(tmp_path, video)
    t, missing = np.array(artifact.t), np.isnan(found[1][:, 0])

    assert t[missing].tolist() == pytest.approx(np.arange(5.1, 6.45, 0.1).tolist())
    assert distance(found[1], path, t)[~missing].max() < 2
    assert stats["paths"] == 2
    observed = np.array(artifact.tracks[0].observed)
    assert not observed[(t > 2.05) & (t < 2.55)].any() and observed[t < 1.95].all()


def test_filled_in_boxes_give_a_position_but_no_evidence(tmp_path):
    def slide(_, t, box):
        return box + np.array((40, 0, 40, 0)) if 3 < t < 3.5 else box

    video = simulate(
        tmp_path, PanoramaRig(), {1: STILL}, 6, edit=slide, filled=lambda _, t: 3 < t < 3.5
    )
    artifact, _, found = positions(tmp_path, video)
    t, observed = np.array(artifact.t), np.array(artifact.tracks[0].observed)
    assert raw_errors(tmp_path, STILL).max() > 2
    assert distance(found[1], STILL, t)[(t > 2.9) & (t < 3.6)].max() < 0.6
    assert not observed[(t > 3.05) & (t < 3.45)].any()
    assert observed[(t < 2.95) | (t > 3.55)].all()


def test_boxes_cut_off_by_the_picture_have_no_position(tmp_path):
    # Walks toward the camera until the picture's bottom edge hides the feet.
    rig = PanoramaRig()
    path = np.column_stack(
        (np.zeros(240 * 9), np.interp(np.arange(240 * 9) / 240, [0, 6], [10, -26]))
    )
    video = simulate(tmp_path, rig, {1: path}, 8)
    artifact, stats, found = positions(tmp_path, video)
    feet_y = [rig.project(t, at(path, [t]), np.zeros(1))[0, 1] for t in artifact.t]
    hidden = np.array(feet_y) > rig.height + 15
    assert hidden.sum() > 10 and np.isnan(found[1][hidden, 0]).all()
    assert distance(found[1], path, np.array(artifact.t))[~np.isnan(found[1][:, 0])].max() < 1.5
    assert stats["boxes_without_foot"] > 50


# ------------------------------------------------------------------- gaps, time, the artifact
def test_no_position_where_the_court_is_lost(tmp_path):
    path = run([(-10, 6), (14, 9)], 12, 12)
    lost = [(2.0, 2.7), (5.03, 5.05)]  # the second is a single frame between two steps
    video = simulate(tmp_path, PanoramaRig(), {1: path}, 8, lost=lost)
    artifact, stats, found = positions(tmp_path, video)
    t, mapped = np.array(artifact.t), np.array(artifact.mapped)

    assert t[~mapped].tolist() == pytest.approx([2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 5.0])
    assert (np.isnan(found[1][:, 0]) == ~mapped).all()
    assert stats["paths"] == 3 and stats["mapped_fraction"] == pytest.approx(1 - 9 / len(t))
    assert [(gap.start_s, gap.end_s) for gap in artifact.gaps] == lost
    assert distance(found[1], path, t)[mapped].max() < 2


def test_artifact_uses_the_films_own_times_and_normalized_court(tmp_path):
    video = simulate(
        tmp_path,
        PlanarRig(),
        {4: STILL, 9: STILL},
        3,
        start_s=2.04,
        fps=60,
        edit=lambda i, t, box: None if i == 9 and t > 2.2 else box,
    )
    artifact, stats, _ = positions(tmp_path, video)
    assert artifact.t[0] == 2.1 and artifact.t[-1] == 5.0 and len(artifact.t) == 30
    # Track 9 was there too briefly to say where; it is left out.
    assert [track.track_id for track in artifact.tracks] == [4]
    assert stats["tracks_without_position"] == 1
    track = artifact.tracks[0]
    uv = SPEC.to_normalized(np.column_stack((track.x_ft, track.y_ft)))
    assert np.column_stack((track.u, track.v)) == pytest.approx(uv, abs=2e-4)
    assert artifact.court.length_ft == 85.75 and artifact.provenance == {"test": True}
    json.dumps(stats, allow_nan=False)


@pytest.mark.parametrize("seconds", [0, 1])
def test_film_without_people(tmp_path, seconds):
    video = simulate(tmp_path, PanoramaRig(), {1: STILL}, seconds, edit=lambda *_: None)
    artifact, stats, _ = positions(tmp_path, video)
    assert artifact.tracks == [] and stats["positions"] == 0
    assert len(artifact.t) == len(artifact.mapped) == 10 * seconds
