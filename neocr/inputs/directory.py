"""Directory watcher input worker."""

import threading
import time

from ..config import config
from ..state import state


class DirectoryWatcher(threading.Thread):
    def __init__(self, path):
        super().__init__(daemon=True)
        self.path = path
        self.delay_seconds = config.get_general('delay_seconds')
        self.skip_existing = config.get_general('skip_existing_images')
        self.last_update = time.monotonic()
        self.allowed_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp', '.avif', '.jxl')

    def get_path_key(self, path):
        return path, path.lstat().st_mtime

    def run(self):
        old_paths = set()
        first_check = True
        while not state.terminated.is_set():
            if state.paused.is_set():
                sleep_time = 0.5
            else:
                sleep_time = self.delay_seconds

            if first_check or not state.paused.is_set():
                for path in self.path.iterdir():
                    if path.suffix.lower() in self.allowed_extensions:
                        path_key = self.get_path_key(path)
                        if path_key not in old_paths:
                            old_paths.add(path_key)

                            skip_add = state.paused.is_set() or (first_check and self.skip_existing)
                            if not skip_add:
                                state.image_queue.put((path, False, None))
                first_check = False

            if not state.terminated.is_set():
                time.sleep(sleep_time)
