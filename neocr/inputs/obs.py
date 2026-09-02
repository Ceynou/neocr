"""OBS websocket screenshot input worker."""

import base64
import io
import queue
import threading
import time

from PIL import Image
from loguru import logger

from ..config import config
from ..state import state
from .error import exit_with_error


class OBSScreenshotThread(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.client = None
        self.last_connection_timestamp = time.monotonic()
        self.host = config.get_general('obs_host')
        self.port = config.get_general('obs_port')
        self.password = config.get_general('obs_password')
        self.quality = config.get_general('obs_quality')
        self.img_format = 'png' if self.quality == -1 else 'jpeg'
        self.quality = None if self.quality == -1 else self.quality

        self.source_override = config.get_general('obs_source_override')
        if self.source_override == '':
            self.source_override = None
            self.is_current_preview_scene = False
        elif self.source_override == 'preview':
            self.source_override = None
            self.is_current_preview_scene = True

    def connect_obs(self, init, connect_immediately):
        import obsws_python as obs

        if self.client:
            try:
                self.client.get_version()
                return False
            except obs.error.OBSSDKError as e:
                if hasattr(e, 'code') and e.code == 207:
                    return False
                pass
            except:
                pass

        timestamp = time.monotonic()
        if (not connect_immediately) and (timestamp - self.last_connection_timestamp <= 1):
            return False
        self.last_connection_timestamp = timestamp

        try:
            self.client = obs.ReqClient(host=self.host, port=self.port, password=self.password)
        except obs.error.OBSSDKError as e:
            if str(e).startswith('failed to identify client'):
                exit_with_error(f'Failed to authenticate to OBS at {self.host}:{self.port}')
        except:
            if init or self.client:
                logger.warning(f'Failed to connect to OBS at {self.host}:{self.port}')
            self.client = None
            return False
        logger.info(f'Connected to OBS at {self.host}:{self.port}')
        return True

    def get_source(self, warn):
        if self.source_override:
            return self.source_override
        try:
            if not self.is_current_preview_scene:
                return self.client.get_current_program_scene().scene_name
            else:
                return self.client.get_current_preview_scene().scene_name
        except Exception as e:
            message = f'OBS get source error: {e}'
            if warn:
                logger.warning(message)
            else:
                logger.debug(message)
            return None

    def write_result(self, result, is_combo):
        if is_combo:
            state.image_queue.put((result, True, None))
        else:
            state.periodic_screenshot_queue.put((result, None))

    def take_screenshot(self, warn):
        import obsws_python as obs

        if not self.client:
            return None

        scene = self.get_source(warn)
        if not scene:
            return None

        try:
            response = self.client.get_source_screenshot(
                name=scene, width=None, height=None, img_format=self.img_format, quality=self.quality
            )

            if response and hasattr(response, 'image_data') and response.image_data:
                image_data = response.image_data.split(',', 1)[-1]
                image_data = base64.b64decode(image_data)
                img = Image.open(io.BytesIO(image_data)).convert('RGBA')
                return img

            raise ValueError('Failed to parse image')
        except obs.error.OBSSDKError as e:
            message = f'OBS screenshot error: {e}'
            if hasattr(e, 'code') and e.code == 600:
                exit_with_error(message)
            elif warn:
                logger.warning(message)
            else:
                logger.debug(message)
        except Exception as e:
            message = f'OBS screenshot error: {e}'
            if warn:
                logger.warning(message)
            else:
                logger.debug(message)
        return None

    def run(self):
        self.connect_obs(True, True)
        while not state.terminated.is_set():
            try:
                is_combo = state.screenshot_request_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            retry = False
            reconnected = False
            while True:
                img = self.take_screenshot(is_combo and ((not retry) or reconnected))
                if img:
                    self.write_result(img, is_combo)
                    break
                else:
                    if retry:
                        break
                    reconnected = self.connect_obs(False, is_combo)
                    if not self.client:
                        break
                    retry = True
