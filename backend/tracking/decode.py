"""Stream upright BGR frames with media timestamps, without expanding a video onto disk.

A phone held sideways or upside down stores the picture that way, with the angle to turn it
by. Players and browsers apply that angle, so frames and metadata here have it applied too.

Timestamps are the file's own, unchanged, because that is what a browser's video.currentTime
counts. If the picture starts half a second after the sound, the first frame is at 0.5.

A film that can't be read raises UnreadableVideo, when it is opened if that can be told by then.
"""
import errno
import http.client
import io
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain
from pathlib import Path

import av
import cv2
import numpy as np

from tracking.config import DecodeConfig
from tracking.schemas import UnreadableVideo, VideoMetadata

# By the counterclockwise angle in the file.
_TURNS = {
    90: cv2.ROTATE_90_COUNTERCLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_CLOCKWISE,
}


@contextmanager
def _blame_the_film():
    try:
        yield
    except av.FFmpegError as exc:
        # PyAV has its own versions of these. They are about this machine, not the film, except for
        # EPERM: FFmpeg says that when it can't say what is wrong, as with a damaged index.
        if isinstance(exc, (OSError, MemoryError)) and exc.errno != errno.EPERM:
            raise
        raise UnreadableVideo(str(exc)) from exc


def _open(path: Path):
    # Some cameras and old editing tools write titles that aren't UTF-8. The pictures are fine.
    return av.open(str(path), metadata_errors="replace")


def _upright(frame: av.VideoFrame, turn: int | None) -> np.ndarray:
    image = frame.to_ndarray(format="bgr24")
    return image if turn is None else cv2.rotate(image, turn)


@dataclass(frozen=True)
class VideoFrame:
    index: int
    timestamp_s: float
    image: np.ndarray


class VideoReader:
    def __init__(self, path: Path, config: DecodeConfig):
        self.path = Path(path)
        self.config = config
        self.container = None

    @_blame_the_film()
    def __enter__(self):
        self.container = _open(self.path)
        try:
            if not self.container.streams.video:
                raise UnreadableVideo(f"No video stream in {self.path}")
            self.stream = self.container.streams.video[0]
            if self.stream.codec_context is None:
                raise UnreadableVideo("Unknown video codec; transcode it first")
            # The same pictures in the same order, up to three times as fast.
            self.stream.thread_type = "AUTO"
            rate = self.stream.average_rate or self.stream.guessed_rate
            if rate is None:
                raise UnreadableVideo("Video has no usable frame rate; transcode it first")
            if self._is_cut_off():
                raise UnreadableVideo("The end of the file is missing")
            self.stored_size = width, height = self.stream.width, self.stream.height
            # The angle comes with each decoded frame, so the first one is needed before
            # iteration starts. __iter__ begins with it.
            decoded = self._decode()
            first = next(decoded, None)
            if first is None:
                raise UnreadableVideo("No frames decoded from this video")
            self.frames = chain([first], decoded)
            angle = first[1].rotation % 360
            self.turn = _TURNS.get(angle)
            if angle in (90, 270):
                width, height = height, width
            self.metadata = VideoMetadata(width=width, height=height, fps=float(rate))
        except Exception:
            self.container.close()
            raise
        return self

    def _is_cut_off(self) -> bool:
        """Whether the pictures stop before the file's index says they do.

        Reading would get as far as the cut, after hours of work on a long film, and then break
        or, more often if there is sound, just stop as if the film were over.
        """
        with _open(self.path) as container:
            stream = container.streams.video[0]
            if stream.duration is None:
                return False  # The file doesn't say how long it should be.
            container.seek((stream.start_time or 0) + stream.duration, stream=stream)
            last_keyframe = next(container.demux(stream))
            return last_keyframe.size == 0

    def _decode(self):
        """(index, frame) for each frame that a browser would show."""
        with _blame_the_film():
            for index, frame in enumerate(self.container.decode(self.stream)):
                # A trimmed film can still hold frames from before its start.
                if frame.time is None or frame.time >= 0:
                    yield index, frame

    def __iter__(self):
        start = None
        previous = -1.0
        emitted = 0
        for index, frame in self.frames:
            timestamp = frame.time
            if timestamp is None:
                timestamp = (start or 0.0) + index / self.metadata.fps
            if start is None:
                start = timestamp
            if timestamp <= previous:
                raise UnreadableVideo("Non-increasing video timestamps; transcode the clip first")
            previous = timestamp
            max_seconds = self.config.max_seconds  # of film, whatever time it starts at
            if max_seconds is not None and timestamp - start >= max_seconds:
                break
            if index % self.config.stride:
                continue
            if (frame.width, frame.height) != self.stored_size:
                raise UnreadableVideo("Frame dimensions changed within the video")
            yield VideoFrame(index, timestamp, _upright(frame, self.turn))
            emitted += 1
            if self.config.max_frames is not None and emitted >= self.config.max_frames:
                break

    def __exit__(self, *exc):
        self.container.close()


# --- Single pictures, also from a link ---

_BLOCK = 1024 * 1024
_ATTEMPTS = 5
# A browser reports the time of a picture rounded, some to ms. Pictures are further apart.
_ROUNDING_S = 0.002


class _RemoteFile(io.RawIOBase):
    """A file behind a link, of which only the blocks that are asked for are downloaded.

    FFmpeg can open links itself, but it repeats them in its errors, and a signed link is a
    credential until it expires. This way FFmpeg never sees it.
    """

    def __init__(self, url: str):
        self._url = url
        self._position = 0
        self._size = 0
        # Sound and pictures can lie far apart in the file, and are read in turns.
        self._block = lru_cache(maxsize=16)(self._download)
        self._block(0)

    def _download(self, number: int) -> bytes:
        first = number * _BLOCK
        request = urllib.request.Request(
            self._url, headers={"Range": f"bytes={first}-{first + _BLOCK - 1}"}
        )
        for attempt in range(1, _ATTEMPTS + 1):
            try:
                with urllib.request.urlopen(request, timeout=10) as response:
                    if response.status != 206:
                        raise RuntimeError("The film's server can't send parts of a file")
                    self._size = int(response.headers["Content-Range"].rpartition("/")[2])
                    data = response.read()
                if len(data) != min(_BLOCK, self._size - first):
                    raise ConnectionError("the connection was cut")
                return data
            except (OSError, http.client.HTTPException) as exc:
                refused = isinstance(exc, urllib.error.HTTPError) and exc.code < 500
                if refused or attempt == _ATTEMPTS:
                    raise RuntimeError(f"Can't download the film: {exc}") from None
                time.sleep(attempt)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self._position, io.SEEK_END: self._size}[whence]
        self._position = start + offset
        return self._position

    def readinto(self, buffer) -> int:
        if self._position >= self._size:
            return 0
        number, offset = divmod(self._position, _BLOCK)
        data = self._block(number)[offset : offset + len(buffer)]
        buffer[: len(data)] = data
        self._position += len(data)
        return len(data)


@contextmanager
def _open_source(source: str | Path):
    """The container and its video stream, from a file or a link."""
    is_link = str(source).startswith(("http://", "https://"))
    file = _RemoteFile(str(source)) if is_link else str(source)
    with _blame_the_film(), av.open(file, metadata_errors="replace") as container:
        if not container.streams.video:
            raise UnreadableVideo("No video stream in this file")
        stream = container.streams.video[0]
        if stream.codec_context is None:
            raise UnreadableVideo("Unknown video codec; transcode it first")
        stream.thread_type = "AUTO"
        yield container, stream


def _end_s(container) -> float | None:
    if container.duration is None:
        return None
    return ((container.start_time or 0) + container.duration) / av.time_base


def film_span(source: str | Path) -> tuple[float, float]:
    """When the film starts and ends, in its own time, as far as the file says."""
    with _open_source(source) as (container, _):
        end = _end_s(container)
        if end is None:
            raise ValueError("The file doesn't say how long the film is")
        return max((container.start_time or 0) / av.time_base, 0.0), end


def read_frames_at(source: str | Path, timestamps: list[float]) -> dict[float, np.ndarray]:
    """The upright picture that is on screen at each time, from a file or an http(s) link.

    Seeks, so only the parts of the film around those times are read. As in a browser, the
    first picture is on screen until the second one, also in a film that starts later than 0.
    Times after the end of the film are left out.
    """
    images = {}
    with _open_source(source) as (container, stream):
        for timestamp in sorted(set(timestamps)):
            frame = _frame_at(container, stream, timestamp)
            if frame is not None:
                images[timestamp] = _upright(frame, _TURNS.get(frame.rotation % 360))
    return images


def _frame_at(container, stream, timestamp: float) -> av.VideoFrame | None:
    end = _end_s(container)
    if end is not None and timestamp > end + _ROUNDING_S:
        return None
    back = 0.0
    while True:
        target = timestamp - back
        from_start = target <= 0
        container.seek(
            (stream.start_time or 0) if from_start else int(target / stream.time_base),
            stream=stream,
        )
        shown = later = None
        for frame in container.decode(stream):
            if frame.time is None or frame.time < 0:
                continue  # as in VideoReader
            if frame.time > timestamp + _ROUNDING_S:
                later = frame
                break
            shown = frame
        if shown or from_start:
            return shown or later
        # A file's index can lead to a keyframe that is shown after the time asked for.
        back = 2 * back or 1.0
