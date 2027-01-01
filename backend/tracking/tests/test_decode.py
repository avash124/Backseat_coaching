"""VideoReader on what cameras, phones and bad copies really produce: films that are stored
turned, that don't start at 0, or that can't be read. read_frames_at on the same films, from disk
and through a link."""

import errno
import http.server
import re
import struct
import threading
import traceback
from fractions import Fraction
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import av
import numpy as np
import pytest

from tracking import decode
from tracking.config import DecodeConfig
from tracking.decode import VideoReader, film_span, read_frames_at
from tracking.schemas import UnreadableVideo
from tracking.tests.test_pipeline import write_video

WIDTH, HEIGHT = 96, 64
TIMES = [0, 0.033, 0.067, 0.11, 0.15, 0.18, 0.22, 0.26]


def scene(number: int) -> np.ndarray:
    """The upright picture: a different gray in each corner, and brighter in every frame."""
    corners = np.array([[0, 60], [120, 180]]) + 10 * number
    gray = np.kron(corners, np.ones((HEIGHT // 2, WIDTH // 2), int))
    return np.repeat(gray[:, :, None], 3, axis=2).astype(np.uint8)


def write_turned(path, images, times, angle: int):
    """Store upright images so that a player has to turn them `angle` counterclockwise."""
    stored = [np.rot90(image, -angle // 90).copy() for image in images]
    write_video(path, stored, times)
    height, width = stored[0].shape[:2]
    a, b, c, d, x, y = {
        0: (1, 0, 0, 1, 0, 0),
        90: (0, -1, 1, 0, 0, width),
        180: (-1, 0, 0, -1, width, height),
        270: (0, 1, -1, 0, height, 0),
    }[angle]
    data = bytearray(path.read_bytes())
    matrix = data.index(b"tkhd") + 44  # where an MP4 track header keeps its display matrix
    struct.pack_into(">8i", data, matrix, *(v << 16 for v in (a, b, 0, c, d, 0, x, y)))
    path.write_bytes(data)
    return path


@pytest.fixture(params=[0, 90, 180, 270])
def clip(request, tmp_path):
    images = [scene(number) for number in range(len(TIMES))]
    return write_turned(tmp_path / "clip.mp4", images, TIMES, request.param)


@pytest.mark.parametrize(
    ("config", "indices"),
    [
        (DecodeConfig(), [0, 1, 2, 3, 4, 5, 6, 7]),
        (DecodeConfig(stride=2), [0, 2, 4, 6]),
        (DecodeConfig(stride=2, max_seconds=0.2), [0, 2, 4]),
        (DecodeConfig(max_frames=1), [0]),
    ],
)
def test_frames_are_upright_and_none_is_skipped_or_repeated(clip, config, indices):
    with VideoReader(clip, config) as reader:
        # Known before the first frame is asked for.
        assert (reader.metadata.width, reader.metadata.height) == (WIDTH, HEIGHT)
        frames = list(reader)
    assert [frame.index for frame in frames] == indices
    assert [frame.timestamp_s for frame in frames] == pytest.approx([TIMES[i] for i in indices])
    for frame in frames:
        assert frame.image.flags.c_contiguous
        assert frame.image.shape == (HEIGHT, WIDTH, 3)
        # Encoding costs about 3 levels. The next frame is 10 brighter, and any other
        # orientation is off by 60 or more.
        assert np.abs(frame.image.astype(int) - scene(frame.index)).mean() < 5


def test_an_unrotated_video_is_passed_on_unchanged(tmp_path):
    noise = np.random.default_rng(0).integers(0, 255, (8, HEIGHT, WIDTH, 3), np.uint8)
    write_video(tmp_path / "clip.mp4", noise, TIMES)
    with av.open(str(tmp_path / "clip.mp4")) as container:
        expected = [frame.to_ndarray(format="bgr24") for frame in container.decode(video=0)]
    with VideoReader(tmp_path / "clip.mp4", DecodeConfig()) as reader:
        np.testing.assert_array_equal([frame.image for frame in reader], expected)


# --- Times ---


@pytest.mark.parametrize("start", [0.5, 3600])
def test_times_are_the_files_own(tmp_path, start):
    """Edge and Chrome show each picture at that time, so that is where its boxes belong."""
    times = [start + time for time in TIMES]
    write_video(tmp_path / "clip.mp4", [scene(0)] * len(times), times)
    with VideoReader(tmp_path / "clip.mp4", DecodeConfig(max_seconds=0.2)) as reader:
        frames = list(reader)
    # Six of them: max_seconds is a length of film, whatever time that starts at.
    assert [frame.timestamp_s for frame in frames] == pytest.approx(times[:6], rel=0, abs=1e-4)


def test_pictures_from_before_the_start_are_skipped(tmp_path):
    """A film that was trimmed without encoding it again can hold some. Browsers hide them."""
    times = [number / 30 - 0.1 for number in range(8)]
    fragmented = {"movflags": "frag_keyframe+delay_moov+default_base_moof"}
    write_video(tmp_path / "clip.mp4", [scene(n) for n in range(8)], times, fragmented)
    with av.open(str(tmp_path / "clip.mp4")) as container:
        assert next(container.decode(video=0)).time == pytest.approx(-0.1, abs=1e-4)

    with VideoReader(tmp_path / "clip.mp4", DecodeConfig()) as reader:
        frames = list(reader)
    assert [frame.index for frame in frames] == [3, 4, 5, 6, 7]
    assert [frame.timestamp_s for frame in frames] == pytest.approx(times[3:], abs=1e-4)
    assert np.abs(frames[0].image.astype(int) - scene(3)).mean() < 5


# --- Films that can't be read ---


@pytest.fixture(scope="module")
def film(tmp_path_factory) -> bytes:
    """A good one. Its index comes first and it has a second keyframe, at picture 250."""
    path = tmp_path_factory.mktemp("film") / "film.mp4"
    noise = np.random.default_rng(0).integers(0, 255, (300, 16, 16, 3), np.uint8)
    write_video(path, noise, [i / 30 for i in range(300)], {"movflags": "faststart"})
    return path.read_bytes()


def cut_off(film):
    return film[: len(film) // 2]


def without_index(film):
    return film.replace(b"moov", b"gone")


def index_to_nowhere(film):
    return film.replace(b"stco", b"gone")  # where the pictures are in the file


def garbage(film):
    return film[:32] + np.random.default_rng(0).bytes(5000)


def empty(_film):
    return b""


def only_sound(_film):
    file = BytesIO()
    with av.open(file, "w", format="mp4") as container:
        stream = container.add_stream("aac", rate=48000, layout="mono")
        silence = av.AudioFrame.from_ndarray(np.zeros((1, 1024), np.float32), "fltp", "mono")
        silence.rate = 48000
        container.mux([*stream.encode(silence), *stream.encode()])
    return file.getvalue()


def unknown_codec(film):
    return film.replace(b"avc1", b"zzzz")


@pytest.mark.parametrize(
    "damage",
    [cut_off, without_index, index_to_nowhere, garbage, empty, only_sound, unknown_codec],
)
def test_an_unreadable_film_is_refused_when_it_is_opened(tmp_path, film, damage):
    path = tmp_path / "film.mp4"
    path.write_bytes(damage(film))
    with pytest.raises(UnreadableVideo), VideoReader(path, DecodeConfig()):
        pytest.fail("It opened")


def test_a_title_that_is_not_utf_8_is_no_reason_to_refuse_a_film(tmp_path, film):
    assert film.count(b"Lavf") == 1  # FFmpeg's own name, which it stores like a title
    (tmp_path / "film.mp4").write_bytes(film.replace(b"Lavf", b"\xc9avf"))
    with VideoReader(tmp_path / "film.mp4", DecodeConfig()) as reader:
        assert len(list(reader)) == 300


def damaged(film):
    middle = len(film) // 2
    return film[:middle] + bytes(4000) + film[middle + 4000 :]


@pytest.mark.parametrize("name", ["damaged.mp4", "same_time.mkv", "two_sizes.h264"])
def test_a_film_can_turn_out_to_be_unreadable_on_the_way(tmp_path, film, name):
    (tmp_path / "damaged.mp4").write_bytes(damaged(film))
    # MKV counts in milliseconds, so the second and third picture get the same time.
    write_video(tmp_path / "same_time.mkv", [scene(0)] * 4, [0, 0.0331, 0.0334, 0.1])
    for size in (64, 128):
        write_video(tmp_path / "part.h264", [np.zeros((size, size, 3), np.uint8)] * 2, TIMES[:2])
        with (tmp_path / "two_sizes.h264").open("ab") as whole:
            whole.write((tmp_path / "part.h264").read_bytes())

    with VideoReader(tmp_path / name, DecodeConfig()) as reader, pytest.raises(UnreadableVideo):
        for frame in reader:
            last = frame.index
    assert last > 0


def test_trouble_on_our_side_is_not_blamed_on_the_film(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError), VideoReader(tmp_path / "gone.mp4", DecodeConfig()):
        pass

    for trouble in (
        av.error.MemoryError(errno.ENOMEM, "Cannot allocate memory"),
        av.error.PermissionError(errno.EACCES, "Permission denied"),
    ):
        monkeypatch.setattr(av, "open", Mock(side_effect=trouble))
        with pytest.raises(type(trouble)), VideoReader(tmp_path / "film.mp4", DecodeConfig()):
            pass


# --- Single pictures ---


@pytest.fixture
def link():
    """Puts bytes behind a signed link. `requests` are (first byte, last byte); `status` and
    `cut` make the server fail."""
    server = SimpleNamespace(film=b"", requests=[], status=[], cut=0)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            asked = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers["Range"])
            first, last = map(int, asked.groups())
            server.requests.append((first, last))
            body = server.film[first : last + 1]
            status = server.status.pop(0) if server.status else 206
            self.send_response(status)
            self.send_header("Content-Range", f"bytes {first}-{last}/{len(server.film)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if server.cut:
                server.cut -= 1
                body = body[: len(body) // 2]
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True).start()
    server.url = f"http://127.0.0.1:{httpd.server_port}/film?X-Amz-Signature=do-not-leak"
    yield server
    httpd.shutdown()
    httpd.server_close()


def film_like(kind: str, path):
    """300 pictures, 20 levels of gray apart from their neighbors', with a keyframe every 48."""
    rate, start, angle, codec = {
        "mp4": (30, 0, 0, "libx264"),
        "turned": (30, 0, 90, "libx264"),
        "late": (30, 1.5, 0, "libx264"),
        "webm": (59.94, 0, 0, "libvpx-vp9"),
    }[kind]
    path = path / ("film.webm" if kind == "webm" else "film.mp4")
    times = [start + i / rate for i in range(300)]
    images = [np.full((48, 64, 3), 20 + 20 * (i % 10), np.uint8) for i in range(300)]
    for i, image in enumerate(images):
        image[:24] = 20 + 20 * (i // 10 % 10)  # the top half counts the tens
    if angle:
        write_turned(path, images, times, angle)
    else:
        options = {"g": "48"}
        if kind == "webm":
            options |= {"deadline": "realtime", "cpu-used": "8"}
        with av.open(str(path), "w") as container:
            stream = container.add_stream(codec, rate=30, options=options)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            stream.codec_context.time_base = Fraction(1, 90000)
            for image, time in zip(images, times, strict=True):
                frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                frame.pts, frame.time_base = round(time * 90000), Fraction(1, 90000)
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
    return path


@pytest.mark.parametrize("kind", ["mp4", "turned", "late", "webm"])
def test_the_picture_on_screen_is_found_by_seeking(tmp_path, link, kind):
    path = film_like(kind, tmp_path)
    with VideoReader(path, DecodeConfig()) as reader:
        frames = list(reader)
    shown = [frame.timestamp_s for frame in frames]
    # The times of pictures (exact, and rounded to ms as a browser may), and between two of them.
    asked = {time: i for i, time in enumerate(shown) if i % 37 in (0, 1)}
    asked |= {round(shown[i], 3): i for i in (47, 48, 49, 200, 299)}
    asked |= {(shown[i] + shown[i + 1]) / 2: i for i in (0, 95, 96, 298)}
    if kind == "late":
        asked |= {0.0: 0, 1.2: 0}  # A browser shows the first picture until then.
    link.film = path.read_bytes()
    for source in (path, link.url):
        images = read_frames_at(source, list(asked))
        assert images.keys() == asked.keys()
        for time, i in asked.items():
            np.testing.assert_array_equal(images[time], frames[i].image, f"{time} is not {i}")
        assert read_frames_at(source, [shown[-1] + 5]) == {}
    start, end = film_span(link.url)
    assert start == pytest.approx(shown[0], abs=0.01)
    assert end == pytest.approx(shown[-1] + shown[1] - shown[0], abs=0.02)


def test_only_the_needed_parts_of_a_film_are_downloaded(tmp_path, link, monkeypatch):
    monkeypatch.setattr(decode, "_BLOCK", 4096)
    noise = np.random.default_rng(0).integers(0, 255, (600, 32, 32, 3), np.uint8)
    path = tmp_path / "film.mp4"
    # The index is at the end, as a camera writes it.
    write_video(path, noise, [i / 30 for i in range(600)])
    link.film = path.read_bytes()
    [image] = read_frames_at(link.url, [9.0]).values()
    np.testing.assert_array_equal(image, read_frames_at(path, [9.0])[9.0])
    asked = {first for first, _ in link.requests}
    assert len(asked) == len(link.requests)  # nothing twice
    assert len(asked) * 4096 < 0.7 * len(link.film)


def test_a_film_index_can_lead_past_the_time():
    """The first keyframe found is shown later than the time, so an earlier one is needed."""

    sought = []

    def pictures(_stream):
        keyframe = 5.0 if sought[-1] > 3 else 2.0
        return iter([SimpleNamespace(time=keyframe + i) for i in range(3)])

    container = SimpleNamespace(
        start_time=0,
        duration=10 * av.time_base,
        seek=lambda offset, stream: sought.append(offset),
        decode=pictures,
    )
    frame = decode._frame_at(container, SimpleNamespace(start_time=0, time_base=1), 4.5)
    assert frame.time == 4.0 and len(sought) > 1


def test_a_broken_connection_is_tried_again(film, link, monkeypatch):
    monkeypatch.setattr(decode.time, "sleep", lambda _: None)
    link.film, link.status, link.cut = film, [503], 1
    assert len(read_frames_at(link.url, [1.0])) == 1


@pytest.mark.parametrize(
    ("trouble", "error", "text"),
    [
        ("expired", RuntimeError, "403"),
        ("no parts", RuntimeError, "parts of a file"),
        ("cut", RuntimeError, "cut|IncompleteRead"),
        ("garbage", UnreadableVideo, "Invalid data"),
        ("sound", UnreadableVideo, "No video stream"),
        ("damaged", UnreadableVideo, None),
    ],
)
def test_errors_never_repeat_the_link(film, link, monkeypatch, capfd, trouble, error, text):
    monkeypatch.setattr(decode.time, "sleep", lambda _: None)
    link.film = {"garbage": garbage, "sound": only_sound, "damaged": damaged}.get(
        trouble, lambda film: film
    )(film)
    link.status = {"expired": [403], "no parts": [200]}.get(trouble, [])
    link.cut = decode._ATTEMPTS if trouble == "cut" else 0
    with pytest.raises(error, match=text) as caught:
        read_frames_at(link.url, [5.0, 9.9])
    printed = capfd.readouterr()
    shown = "".join(traceback.format_exception(caught.value))
    for place in (shown, printed.out, printed.err):
        assert "do-not-leak" not in place and "127.0.0.1" not in place
