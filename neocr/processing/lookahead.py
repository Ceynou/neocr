"""Prepares the next image while the current one is being read.

Images wait in `state.image_queue`. This thread takes them in order, finds (and
if necessary loads) the pipeline each one asks for and runs its first half:
decoding, detection and cropping. The main loop reads the prepared pages in the
same order. So the detector works on the next page while the recognizer is busy
with this one, and a model being loaded does not hold up the pages before it.
Only one finished page waits at a time: a long queue costs no memory.

Screen captures pass through unprepared, because the output stage skips frames
that did not change.
"""

import queue
import threading
from dataclasses import dataclass
from typing import Any, Optional

from loguru import logger

from ..state import state


@dataclass
class Job:
    image: Any
    is_screen_capture: bool = False
    screen_capture_properties: Any = None
    pipeline: Any = None            # None: whichever is active when the image is read
    settings: Any = None            # None: the pipeline's own
    page: Any = None                # Set once the first half is done
    error: Optional[str] = None
    reply: Any = None               # Answers a WebSocket request that has an `id`

    @property
    def cancelled(self):
        """The client that asked is gone, and nobody else gets the answer."""
        return self.reply is not None and self.reply.closed


class LookAhead(threading.Thread):
    def __init__(self, resolve):
        """`resolve` turns an entry of the image queue into a Job."""
        super().__init__(daemon=True, name='neocr-lookahead')
        self.resolve = resolve
        self.ready = queue.Queue(maxsize=1)

    def run(self):
        while not state.terminated.is_set():
            try:
                item = state.image_queue.get(timeout=.5)
            except queue.Empty:
                continue
            job = self.resolve(item)
            if job.cancelled:
                continue
            if job.error is None and not job.is_screen_capture and getattr(job.pipeline, 'lookahead', False):
                try:
                    job.page = job.pipeline.prepare(job.image, settings=job.settings)
                except Exception as error:
                    # The reading stage starts over and reports the error like any other.
                    logger.debug(f'Could not prepare an image ahead: {error}')
            while not state.terminated.is_set():
                try:
                    self.ready.put(job, timeout=.5)
                    break
                except queue.Full:
                    continue

    def next(self, timeout=0):
        """The next job in arrival order, or None if there is none within `timeout` seconds."""
        try:
            return self.ready.get(timeout=timeout) if timeout else self.ready.get_nowait()
        except queue.Empty:
            return None
