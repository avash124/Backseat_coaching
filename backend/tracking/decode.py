"""Stream upright BGR frames with media timestamps, without expanding a video onto disk.

A phone held sideways or upside down stores the picture that way, with the angle to turn it
by. Players and browsers apply that angle, so frames and metadata here have it applied too.

Timestamps are the file's own, unchanged, because that is what a browser's video.currentTime
counts. If the picture starts half a second after the sound, the first frame is at 0.5.

A film that can't be read raises UnreadableVideo, when it is opened if that can be told by then.
"""
import errno
from contextlib import contextmanager
from dataclasses import dataclass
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
            image = frame.to_ndarray(format="bgr24")
            if self.turn is not None:
                image = cv2.rotate(image, self.turn)
            yield VideoFrame(index, timestamp, image)
            emitted += 1
            if self.config.max_frames is not None and emitted >= self.config.max_frames:
                break

    def __exit__(self, *exc):
        self.container.close()
