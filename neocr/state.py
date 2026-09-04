"""
Shared runtime state for the neocr orchestrator and its worker threads.

Worker classes (inputs, processing) read and write fields on the `state`
singleton instead of module-level globals: this keeps the modules
importable independently and multiprocessing/spawn friendly (state is
re-created by run() at startup).
"""

import collections
import queue
import threading
from types import SimpleNamespace


class State:
    def __init__(self):
        # lifecycle
        self.terminated = threading.Event()
        self.paused = threading.Event()
        self.is_bundled = False

        # queues
        self.image_queue = queue.Queue()
        self.screenshot_request_queue = queue.Queue()
        self.periodic_screenshot_queue = queue.Queue()
        self.tray_result_queue = None
        self.tray_command_queue = None

        # events
        self.coordinate_selector_event = threading.Event()

        # pipelines (OcrPipeline instances) + switching state
        self.engine_instances = []
        self.engine_keys = []
        self.engine_index = 0
        self.engine_index_2 = -1

        # workers set by run()
        self.state_handlers = None
        self.auto_pause_handler = None
        self.clipboard_thread = None
        self.websocket_server_thread = None
        self.screenshot_thread = None
        self.output_result = None

        # misc
        self.notifier = None
        self.log_buffer = collections.deque(maxlen=500)
        self.log_queue = None
        self.log_viewer_process = None
        self.key_combos = {}
        self.screen_capture_periodic = False
        self.coordinate_picker_process = None
        self.active_engine_config = None
        self.pipeline_manager = None
        self.language = None

    def reset(self):
        """Re-initialize mutable fields (fresh run in the same process)."""
        self.__init__()
        return self


state = State()
