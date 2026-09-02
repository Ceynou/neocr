"""Shared fatal-error helper for input worker modules."""

import sys
import threading

from loguru import logger

from ..state import state


def exit_with_error(error):
    if error:
        logger.error(error)
    state_handlers = getattr(state, 'state_handlers', None)
    if state_handlers is not None:
        state_handlers.terminate_handler()
    if getattr(state, 'is_bundled', False) and threading.current_thread() is threading.main_thread():
        pass
    sys.exit(1)
