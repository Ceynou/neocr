"""Global state handlers: pause, engine switching, termination."""

import sys

from loguru import logger

from ..config import config
from ..state import state


def terminate_selector_if_running():
    selector = getattr(state, 'coordinate_picker_process', None)
    if selector is not None and selector.is_alive():
        selector.terminate()


class StateHandlers:
    def __init__(self):
        self.tray_enabled = state.is_bundled or config.get_general('tray_icon')

    def pause_handler(self, notify=True, notify_tray=True):
        message = 'Unpaused!' if state.paused.is_set() else 'Paused!'

        if state.auto_pause_handler:
            state.auto_pause_handler.stop_timer()
        if notify and state.notifier:
            state.notifier.send(title='neocr', message=message, urgency=_get_notification_urgency())
        logger.info(message)
        state.paused.clear() if state.paused.is_set() else state.paused.set()
        if notify_tray and self.tray_enabled and state.tray_command_queue:
            state.tray_command_queue.put(('update_pause', state.paused.is_set()))

    def engine_change_handler(self, user_input='s', notify=True, notify_tray=True):
        old_engine_index = state.engine_index

        if user_input.lower() == 's':
            if state.engine_index == len(state.engine_keys) - 1:
                state.engine_index = 0
            else:
                state.engine_index += 1
        elif user_input.lower() != '' and user_input.lower() in state.engine_keys:
            state.engine_index = state.engine_keys.index(user_input.lower())
        if state.engine_index != old_engine_index:
            pipeline = state.engine_instances[state.engine_index]
            new_engine_name = pipeline.readable_name
            if notify and state.notifier:
                state.notifier.send(title='neocr', message=f'Switched to {new_engine_name}', urgency=_get_notification_urgency())
            if notify_tray and self.tray_enabled and state.tray_command_queue:
                state.tray_command_queue.put(('update_engine', pipeline.name))
            logger.opt(colors=True).info(f'Switched to <cyan>{new_engine_name}</>!')
            _sync_active_engine_config()

    def terminate_handler(self, sig=None, frame=None):
        if not state.terminated.is_set():
            logger.info('Terminated!')
            state.terminated.set()
            terminate_selector_if_running()


def _get_notification_urgency():
    try:
        from desktop_notifier.base import Urgency
    except ImportError:
        return None
    if sys.platform == 'win32':
        return Urgency.Low
    return Urgency.Normal


def _sync_active_engine_config():
    """Keep the engine selection visible to websocket config queries."""
    try:
        from ..inputs.websocket_server import set_active_engine_config
        pipeline = state.engine_instances[state.engine_index] if state.engine_instances else None
        active = {'pipeline': pipeline.name if pipeline else None}
        if pipeline is not None:
            active['detector'] = pipeline.detector.name if pipeline.detector is not None else None
            active['recognizer'] = pipeline.recognizer.name if pipeline.recognizer is not None else None
            active['unified'] = pipeline.unified.name if pipeline.unified is not None else None
            active['region_detector'] = pipeline.region_detector.name if pipeline.region_detector is not None else None
        set_active_engine_config(active)
    except Exception:
        pass
