"""
Result post-processing and output: OCR result -> text/JSON -> sink
(clipboard, websocket, file). Includes the two-pass screen capture
re-OCR worker and the auto-pause countdown.
"""

import json
import os
import queue
import re
import sys
import threading
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from loguru import logger

from ..config import config
from ..pipeline.settings import Settings, normalize_text
from ..state import state
from .text_filtering import TextFiltering

is_wayland = sys.platform == 'linux' and 'wayland' in os.environ.get('XDG_SESSION_TYPE', '')


def _json_default(obj):
    import numpy as np
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f'Object of type {obj.__class__.__name__} is not JSON serializable')


def are_images_identical(img1, img2):
    if None in (img1, img2):
        return False
    return img1.size == img2.size and img1.mode == img2.mode and img1.tobytes() == img2.tobytes()


def get_notification_urgency():
    try:
        from desktop_notifier.base import Urgency
    except ImportError:
        return None
    if sys.platform == 'win32':
        return Urgency.Low
    return Urgency.Normal


class AutopauseTimer:
    def __init__(self):
        self.timeout = config.get_general('auto_pause')
        self.timer_thread = threading.Thread(target=self._countdown, daemon=True)
        self.running = True
        self.countdown_active = threading.Event()
        self.allow_auto_pause = threading.Event()
        self.seconds_remaining = 0
        self.lock = threading.Lock()
        self.timer_thread.start()

    def start_timer(self):
        with self.lock:
            self.seconds_remaining = self.timeout
        self.allow_auto_pause.set()
        self.countdown_active.set()

    def stop_timer(self):
        self.countdown_active.clear()
        self.allow_auto_pause.set()

    def stop(self):
        self.running = False
        self.allow_auto_pause.set()
        self.countdown_active.set()
        if self.timer_thread.is_alive():
            self.timer_thread.join()

    def _countdown(self):
        while self.running:
            self.countdown_active.wait()
            if not self.running:
                break

            while self.running and self.countdown_active.is_set() and self.seconds_remaining > 0:
                time.sleep(1)
                with self.lock:
                    self.seconds_remaining -= 1

            self.allow_auto_pause.wait()

            if self.running and self.countdown_active.is_set() and self.seconds_remaining == 0:
                self.countdown_active.clear()
                if not (state.paused.is_set() or state.terminated.is_set()):
                    state.state_handlers.pause_handler(True, True)


class SecondPassThread:
    """Re-OCRs changed screen regions with the primary pipeline, off-thread."""

    def __init__(self):
        self.input_queue = queue.Queue()
        self.output_queue = queue.Queue()
        self.ocr_thread = None
        self.running = False

    def start(self):
        if self.ocr_thread is None or not self.ocr_thread.is_alive():
            self.running = True
            self.ocr_thread = threading.Thread(target=self._process_ocr, daemon=True)
            self.ocr_thread.start()

    def stop(self):
        self.running = False
        if self.ocr_thread and self.ocr_thread.is_alive():
            self.ocr_thread.join()
        while not self.input_queue.empty():
            self.input_queue.get()
        while not self.output_queue.empty():
            self.output_queue.get()

    def _process_ocr(self):
        while self.running:
            try:
                img, engine_index_local, recovered_lines_count = self.input_queue.get(timeout=0.5)

                engine_instance = state.engine_instances[engine_index_local]
                start_time = time.monotonic()
                res, result_data = engine_instance(img)
                end_time = time.monotonic()

                self.output_queue.put((engine_instance.readable_name, res, result_data, end_time - start_time, recovered_lines_count))
            except queue.Empty:
                continue

    def submit_task(self, img, engine_index_local, recovered_lines_count):
        self.input_queue.put((img, engine_index_local, recovered_lines_count))

    def get_result(self):
        try:
            return self.output_queue.get_nowait()
        except queue.Empty:
            return None


class OutputResult:
    def __init__(self):
        self.screen_capture_periodic = config.get_general('screen_capture_delay_seconds') != -1
        self.verbosity = config.get_general('verbosity')
        self.notifications = config.get_general('notifications')
        self.write_to = config.get_general('write_to')
        self.wayland_use_wlclipboard = config.get_general('wayland_use_wlclipboard')
        self._filterings = {}
        self.second_pass_thread = SecondPassThread()
        self.previous_image = None

    def _settings_key(self, settings: Settings):
        return tuple(sorted(settings.values.items()))

    def _get_filtering(self, settings: Settings):
        key = self._settings_key(settings)
        if key not in self._filterings:
            self._filterings[key] = TextFiltering(settings)
        return self._filterings[key]

    def _post_process(self, text, settings: Settings):
        def separator(value):
            return value.replace('\\r', '\r').replace('\\n', '\n').replace('\\t', '\t')

        line_separator = '' if settings.join_lines else separator(settings.line_separator)
        paragraph_separator = '' if settings.join_paragraphs else separator(settings.paragraph_separator)

        paragraphs = []

        current_paragraph = []
        for line in text:
            if line == '\n':
                if current_paragraph:
                    paragraph = line_separator.join(current_paragraph)
                    paragraphs.append(paragraph)
                    current_paragraph = []
                continue
            current_paragraph.append(line)

        if current_paragraph:
            paragraph = line_separator.join(current_paragraph)
            paragraphs.append(paragraph)

        return paragraph_separator.join(paragraphs)

    def _extract_lines_from_result(self, result_data, settings):
        lines = []
        for p in result_data.paragraphs:
            for l in p.lines:
                lines.append(self._get_filtering(settings).get_line_text(l).strip())
            lines.append('\n')
        return lines

    def _copy_to_clipboard(self, string):
        if sys.platform == 'win32':
            import pywintypes
            import win32clipboard
            import win32con
            wait_counter = 0
            while True:
                try:
                    win32clipboard.OpenClipboard()
                    break
                except pywintypes.error:
                    pass
                if wait_counter == 3:
                    return
                time.sleep(0.1)
                wait_counter += 1
            try:
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardData(win32con.CF_UNICODETEXT, string)
            except pywintypes.error:
                pass
            try:
                win32clipboard.CloseClipboard()
            except pywintypes.error:
                pass
        elif sys.platform == 'darwin':
            import objc
            from AppKit import NSPasteboard, NSString
            with objc.autorelease_pool():
                pb = NSPasteboard.generalPasteboard()
                pb.clearContents()
                ns_string = NSString.stringWithString_(string)
                pb.writeObjects_([ns_string])
        elif is_wayland and not self.wayland_use_wlclipboard:
            state.clipboard_thread.copy_text(string)
        else:
            import pyperclip
            pyperclip.copy(string)

    def _send_output(self, img_or_path, string, settings):
        if self.write_to == 'websocket':
            state.websocket_server_thread.send_text(string)
        elif self.write_to == 'clipboard':
            self._copy_to_clipboard(string)
        else:
            if isinstance(img_or_path, Path):
                file_name = img_or_path.name
            else:
                file_name = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
            extension = '.json' if settings.output_format == 'json' else '.txt'
            file_path = Path(self.write_to) / (str(file_name) + extension)
            with file_path.open('w' if settings.output_format == 'json' else 'a', encoding='utf-8') as f:
                f.write(string)

    def __call__(self, img_or_path, screen_capture_properties, filter_text, auto_pause, notify, request_config=None, request_settings=None,
                 page=None, reply=None):
        """`page`: the image after the first half of `request_config`'s run, if that is already done.
        `reply`: the client to answer instead of every WebSocket listener."""
        engine_index_local = state.engine_index
        engine_instance = request_config if request_config is not None else state.engine_instances[engine_index_local]
        settings = request_settings or getattr(engine_instance, 'settings', None) or Settings()
        two_pass_processing_active = False
        result_data = None

        skip_ocr = False
        if filter_text and are_images_identical(img_or_path, self.previous_image):
            skip_ocr = True

        if filter_text and self.screen_capture_periodic and request_config is None:
            if state.engine_index_2 != -1 and state.engine_index_2 != engine_index_local and engine_instance.threading_support:
                two_pass_processing_active = True
                engine_instance_2 = state.engine_instances[state.engine_index_2]
                engine_name = engine_instance_2.readable_name
                if skip_ocr and engine_name == self.previous_engine_name:
                    res2 = True
                    result_data_2 = self.previous_result_data
                    processing_time = self.previous_processing_time
                else:
                    start_time = time.monotonic()
                    res2, result_data_2 = engine_instance_2(img_or_path)
                    end_time = time.monotonic()
                    processing_time = end_time - start_time
                    if res2:
                        self.previous_image = img_or_path
                        self.previous_result_data = result_data_2
                        self.previous_processing_time = processing_time
                        self.previous_engine_name = engine_name

                if not res2:
                    logger.opt(colors=True).warning(f'<cyan>{engine_name}</> reported an error after {processing_time:0.03f}s: {{}}', result_data_2)
                else:
                    changed_lines_count, recovered_lines_count, changed_regions_image = self._get_filtering(settings).find_changed_lines(img_or_path, result_data_2)

                    if changed_lines_count or recovered_lines_count:
                        if self.verbosity != 0:
                            logger.opt(colors=True).info(f"<cyan>{engine_name}</> found {changed_lines_count + recovered_lines_count} changed line(s) in {processing_time:0.03f}s, re-OCRing with <cyan>{engine_instance.readable_name}</>")

                        if changed_regions_image:
                            img_or_path = changed_regions_image

                        self.second_pass_thread.start()
                        self.second_pass_thread.submit_task(img_or_path, engine_index_local, recovered_lines_count)

                second_pass_result = self.second_pass_thread.get_result()
                if second_pass_result:
                    engine_name, res, result_data, processing_time, recovered_lines_count = second_pass_result
                    skip_ocr = False
                else:
                    return
            else:
                self.second_pass_thread.stop()

        if state.auto_pause_handler and auto_pause:
            state.auto_pause_handler.allow_auto_pause.clear()

        if not result_data:
            engine_name = engine_instance.readable_name
            if skip_ocr and engine_name == self.previous_engine_name:
                res = True
                result_data = self.previous_result_data
                processing_time = self.previous_processing_time
            else:
                start_time = time.monotonic()
                res, result_data = engine_instance(img_or_path if page is None else page, settings=settings)
                end_time = time.monotonic()
                processing_time = end_time - start_time + (page.seconds if page is not None else 0)
                if filter_text and (not two_pass_processing_active) and res:
                    self.previous_image = img_or_path
                    self.previous_result_data = result_data
                    self.previous_processing_time = processing_time
                    self.previous_engine_name = engine_name
            recovered_lines_count = 0

        if not res:
            if state.auto_pause_handler and auto_pause:
                state.auto_pause_handler.stop_timer()
            logger.opt(colors=True).warning(f'<cyan>{engine_name}</> reported an error after {processing_time:0.03f}s: {{}}', result_data)
            if reply is not None:
                reply.send({'type': 'error', 'pipeline': engine_instance.name, 'message': str(result_data)})
            elif self.write_to == 'websocket' and state.websocket_server_thread:
                state.websocket_server_thread.send_text(json.dumps({'type': 'error', 'pipeline': engine_instance.name,
                                                                   'message': str(result_data)}))
            return False

        from ..pipeline.data_types import OcrResult
        if isinstance(result_data, OcrResult):
            if result_data.paragraphs or result_data.whole_image_texts is None:
                if screen_capture_properties:
                    result_data = replace(result_data, image_properties=replace(result_data.image_properties))
                    x, y, window_handle, window_x, window_y, window_scale = screen_capture_properties
                    if window_scale != 1:
                        result_data.image_properties.source_width = result_data.image_properties.width
                        result_data.image_properties.source_height = result_data.image_properties.height
                        result_data.image_properties.width = int(result_data.image_properties.width * window_scale)
                        result_data.image_properties.height = int(result_data.image_properties.height * window_scale)
                    if x is not None and y is not None:
                        result_data.image_properties.x = int(x)
                        result_data.image_properties.y = int(y)
                    if window_handle:
                        result_data.image_properties.window_handle = int(window_handle)
                    if window_x is not None and window_y is not None:
                        result_data.image_properties.window_x = int(window_x)
                        result_data.image_properties.window_y = int(window_y)
                # Pipeline processing already orders/normalizes structured text.
                # Rebuilding the tree here discarded polygons, classes, masks and IDs.
                result_data_text = self._extract_lines_from_result(result_data, settings)
            else:
                result_data_text = result_data.whole_image_texts
        else:
            result_data_text = result_data

        if filter_text:
            changed_lines, changed_lines_count = self._get_filtering(settings).find_changed_lines_text(result_data_text, two_pass_processing_active, recovered_lines_count)
            if self.screen_capture_periodic and not changed_lines_count:
                if state.auto_pause_handler and auto_pause:
                    state.auto_pause_handler.allow_auto_pause.set()
                return
            output_text = self._post_process(changed_lines, settings)
        else:
            output_text = self._post_process(result_data_text, settings)

        if settings.output_format == 'json':
            output_string = json.dumps({**({'id': reply.id} if reply is not None else {}), **asdict(result_data)},
                                       ensure_ascii=False, default=_json_default)
        else:
            output_string = output_text

        if self.verbosity != 0:
            if self.verbosity < -1:
                log_message = ': ' + output_text
            elif self.verbosity == -1:
                log_message = ''
            else:
                log_message = ': ' + (output_text if len(output_text) <= self.verbosity else output_text[:self.verbosity] + '[...]')

            logger.opt(colors=True).info(f'Text recognized in {processing_time:0.03f}s using <cyan>{engine_name}</>{{}}', log_message)

        if notify and self.notifications and state.notifier:
            state.notifier.send(title='neocr', message='Text recognized: ' + output_text, urgency=get_notification_urgency())

        if reply is not None:
            if settings.output_format == 'json':
                reply.send_raw(output_string)
            else:
                reply.send({'type': 'text', 'text': output_string})
        if reply is None or self.write_to != 'websocket':
            self._send_output(img_or_path, output_string, settings)

        if state.auto_pause_handler and auto_pause:
            if not state.paused.is_set():
                state.auto_pause_handler.start_timer()
            else:
                state.auto_pause_handler.stop_timer()
        return True
