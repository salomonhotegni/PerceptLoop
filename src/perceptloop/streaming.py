from collections.abc import Callable, Iterator
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import perf_counter

import cv2

from .core import Frame, Image, Settings


class OfflineFrames:
    """Pull decoded images in order. Decoding contributes to wall time, not queue age."""

    live = paced = drop = False
    dropped = 0
    pressure = 0.0

    def __init__(self, images: Iterator[Image], fps: float) -> None:
        if not 0 < fps <= 1000:
            raise ValueError("Invalid source FPS")
        self.images = images
        self.fps = fps
        self.captured = 0

    def next_frame(self) -> Frame | None:
        try:
            image = next(self.images)
        except StopIteration:
            return None
        self.captured += 1
        return Frame(self.captured - 1, perf_counter(), image)

    def close(self) -> None:
        if close := getattr(self.images, "close", None):
            close()


class Stream:
    """One capture owner. Live sources evict stale frames, offline files block."""

    @property
    def pressure(self) -> float:
        return self.queue.qsize() / self.queue.maxsize if self.drop else 0.0

    def __init__(self, source: str, cfg: Settings, offline: bool = False, camera: int = 0) -> None:
        self.live = source == "webcam"
        if not self.live and not Path(source).is_file():
            raise ValueError(f"Missing video: {source}")
        self.cap = cv2.VideoCapture(camera if self.live else source)
        if not self.cap.isOpened():
            self.cap.release()
            raise ValueError(f"Cannot open {source}")
        if self.live:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            # Phone videos are often stored sideways with a rotation mark.
            self.cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.paced = not (self.live or offline)
        if self.paced and not 0 < self.fps <= 1000:
            self.cap.release()
            raise ValueError("Invalid source FPS, use offline benchmark")
        self.drop = self.live or self.paced
        self.queue: Queue[Frame] = Queue(cfg.buffer)
        self.stop = Event()
        self.done = Event()
        self.activity = Event() if cfg.event_driven else None
        self.wakeups = 0
        self.error: Exception | None = None
        self.captured = self.dropped = 0
        self._first: Image | None = None
        self.thread = Thread(target=self._read, daemon=True)

    def preview(self) -> Image:
        """Decode one file frame before starting the capture thread."""
        if self.live or self.thread.ident is not None or self.stop.is_set():
            raise ValueError("A preview requires an unstarted local video capture")
        if self._first is None:
            ok, image = self.cap.read()
            if not ok or image is None:
                raise RuntimeError("Capture failed to return a frame")
            self._first = image
        return self._first.copy()

    def _publish(self, frame: Frame) -> None:
        while not self.stop.is_set():
            try:
                self.queue.put(frame, block=not self.drop, timeout=None if self.drop else 0.1)
                if self.activity:
                    self.activity.set()
                return
            except Full:
                if self.drop:
                    try:
                        self.queue.get_nowait()
                        self.dropped += 1
                    except Empty:
                        continue

    def _read(self) -> None:
        start = perf_counter()
        try:
            while not self.stop.is_set():
                if self.paced and self.stop.wait(
                    max(0, start + self.captured / self.fps - perf_counter())
                ):
                    break
                if self._first is not None:
                    image, self._first = self._first, None
                else:
                    ok, image = self.cap.read()
                    if not ok or image is None:
                        if self.live or not self.captured:
                            raise RuntimeError("Capture failed to return a frame")
                        break
                frame = Frame(self.captured, perf_counter(), image)
                self.captured += 1
                self._publish(frame)
        except Exception as exc:
            self.error = exc
        finally:
            self.cap.release()
            self.done.set()
            if self.activity:
                self.activity.set()

    def next_frame(self, on_idle: Callable[[], None] | None = None) -> Frame | None:
        deadline = perf_counter() + 10
        while True:
            # Clear before checking either producer. A later notification
            # remains set even if it races the transition into wait().
            if self.activity:
                self.activity.clear()
            if self.done.is_set() and self.queue.empty():
                if self.error:
                    raise self.error
                return None
            if self.activity:
                try:
                    return self.queue.get_nowait()
                except Empty:
                    pass
                if on_idle:
                    on_idle()
                if not self.activity.wait(max(0, deadline - perf_counter())):
                    raise TimeoutError("Capture stalled for 10 seconds")
                self.wakeups += 1
                continue
            try:
                return self.queue.get(timeout=0.05)
            except Empty:
                if perf_counter() > deadline:
                    raise TimeoutError("Capture stalled for 10 seconds") from None

    def close(self) -> None:
        self.stop.set()
        if self.activity:
            self.activity.set()
        if self.thread.ident is None:
            self._first = None
            self.cap.release()
            return
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise TimeoutError("Capture driver did not stop")
