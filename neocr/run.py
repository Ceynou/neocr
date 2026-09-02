"""
neocr orchestrator: wires input sources, pipelines and outputs together.

The heavy lifting lives in dedicated packages:
  neocr.inputs      image sources (clipboard, directory, websocket, ...)
  neocr.processing  text filtering, output handling, state transitions
  neocr.engines     the OCR engine registry (detectors/recognizers/unified)
  neocr.pipeline    result types and the detector+recognizer assembly
"""

import atexit
import collections
import ctypes
import errno
import fcntl
import json
import multiprocessing
import os
import queue
import signal
import sys
import threading
import time
import urllib.request
from pathlib import Path

from loguru import logger

from . import __version_string__
from .config import config
from .state import State, state
from .pipeline.pipeline import build_pipeline
from .pipeline.data_types import OcrResult
from .engines.registry import AVAILABLE_DETECTORS, AVAILABLE_RECOGNIZERS, AVAILABLE_UNIFIED
from .inputs.clipboard import ClipboardThread
from .inputs.directory import DirectoryWatcher
from .inputs.error import exit_with_error
from .inputs.obs import OBSScreenshotThread
from .inputs.screencapture import ScreenshotThread
from .inputs.unixsocket import start_unix_socket_server
from .inputs.wayland_clipboard import WaylandClipboardThread
from .inputs.websocket_server import WebsocketServerThread, set_active_engine_config
from .processing.handlers import StateHandlers, _sync_active_engine_config
from .processing.output import AutopauseTimer, OutputResult

is_wayland = sys.platform == 'linux' and 'wayland' in os.environ.get('XDG_SESSION_TYPE', '')

_non_path_inputs = ('screencapture', 'clipboard', 'websocket', 'unixsocket', 'obs')
_request_pipelines = {}
_request_pipelines_lock = threading.Lock()


def get_current_version():
    return __version_string__


def get_latest_version():
    try:
        with urllib.request.urlopen('https://pypi.org/pypi/neocr/json', timeout=1) as response:
            data = json.loads(response.read())
            return data['info']['version']
    except:
        return 'unknown'


def ensure_macos_permissions():
    import subprocess
    permissions = [
        ('Accessibility', 'osascript -e \'tell application "System Events" to get UI element enabled of process "neocr"\''),
        ('Screen capture', 'screencapture -x /tmp/neocr_screen_capture_test.png'),
    ]
    for name, command in permissions:
        result = subprocess.run(command, shell=True, capture_output=True)
        if result.returncode != 0:
            exit_with_error(f'{name} permission is required. Please grant it in System Settings.')


def list_engines():
    from dataclasses import asdict

    def show(kind, engines):
        if not engines:
            return
        print(f'\n{kind.capitalize()} engines:')
        for name, cls in sorted(engines.items()):
            languages = ', '.join(cls.languages) if getattr(cls, 'languages', None) else 'auto/multi'
            platforms = '/'.join(cls.platforms) if getattr(cls, 'platforms', None) else 'any'
            caps = cls.capabilities.readable() if getattr(cls, 'capabilities', None) else 'unknown'
            location = 'local' if cls.local else 'remote'
            print(f'  {name:<16} {cls.readable_name:<34} languages: {languages:<14} platforms: {platforms:<14} {location}')
            print(f'  {"":<16} capabilities: {caps}')
            if getattr(cls, 'requirements', None):
                print(f'  {"":<16} requires: {", ".join(cls.requirements)}')

    show('unified', AVAILABLE_UNIFIED)
    show('detector', AVAILABLE_DETECTORS)
    show('recognizer', AVAILABLE_RECOGNIZERS)
    print('\nPair any detector with any recognizer: --detector <name> --recognizer <name>')
    print('Or use a single-pass engine: --engine <name>')
    print('Engine configurations accept per-model settings in [section] entries of the config file.')


def parse_engine_entry(entry):
    """Parse one `engines` config entry: 'unified_name' or 'detector+recognizer'."""
    entry = entry.strip().lower()
    if not entry:
        return None
    if '+' in entry:
        parts = entry.split('+')
        if len(parts) != 2:
            logger.warning(f'Invalid engine configuration "{entry}" (expected detector+recognizer)')
            return None
        return ('pair', parts[0].strip(), parts[1].strip())
    return ('unified', entry)


def _assign_key(base, used):
    for ch in base:
        if ch.isalpha() and ch.lower() not in used:
            used.add(ch.lower())
            return ch.lower()
    for code in range(ord('a'), ord('z') + 1):
        ch = chr(code)
        if ch not in used:
            used.add(ch)
            return ch
    return ''


def load_engines():
    """Build the list of active pipelines from config. Returns (instances, keys)."""
    output_format = config.get_general('output_format')
    engines_setting = config.get_general('engines') or []
    default_engine_setting = (config.get_general('engine') or '').strip()
    secondary_engine_setting = (config.get_general('engine_secondary') or '').strip()
    language = config.get_general('language')
    crop_padding_mode = config.get_general('crop_padding_mode')
    crop_padding_ratio = config.get_general('crop_padding_ratio')

    def getter(section):
        return config.get_engine(section)

    entries = []
    if isinstance(engines_setting, str):
        entries = [e for e in engines_setting.split(',') if e.strip()]
    elif isinstance(engines_setting, list):
        entries = engines_setting

    # CLI/config overrides for a single pipeline get priority in the list
    override_detector = (config.get_general('detector') or '').strip()
    override_recognizer = (config.get_general('recognizer') or '').strip()
    override_unified = default_engine_setting
    has_override = bool(override_unified or override_detector or override_recognizer)

    if not entries and not has_override:
        # default: canonical local pair + every unified engine
        entries = ['ctd+manga_ocr'] + sorted(AVAILABLE_UNIFIED.keys())

    parsed = [parse_engine_entry(e) for e in entries]
    parsed = [p for p in parsed if p]
    if has_override:
        if override_unified:
            parsed.insert(0, ('unified', override_unified.lower()))
        elif override_recognizer:
            parsed.insert(0, ('pair', override_detector.lower(), override_recognizer.lower()))

    instances = []
    used_keys = []
    for spec in parsed:
        if state.terminated.is_set():
            break
        if spec[0] == 'unified':
            pipeline = build_pipeline(None, None, spec[1], getter, language, crop_padding_mode, crop_padding_ratio)
            base_key = pipeline.unified.key if pipeline and pipeline.unified else spec[1]
        else:
            pipeline = build_pipeline(spec[1], spec[2], None, getter, language, crop_padding_mode, crop_padding_ratio)
            base_key = spec[1][:1] or 'x'
        if pipeline is None or not pipeline.available:
            continue
        if pipeline.unified is None and pipeline.detector is None:
            # recognizer-only pipelines have no coordinates
            if output_format == 'json':
                logger.warning(f'Skipping {pipeline.readable_name} as it does not support JSON output')
                continue
        instances.append(pipeline)
        used_keys.append(_assign_key(base_key, set(k for k in used_keys)))

    return instances, used_keys


def get_or_build_request_pipeline(request):
    """Build (and cache) a pipeline for a per-image engine request (websocket JSON)."""
    detector = (request.get('detector') or '').strip().lower() or None
    recognizer = (request.get('recognizer') or '').strip().lower() or None
    unified = (request.get('unified') or (request.get('engine') or '')).strip().lower() or None
    language = (request.get('language') or config.get_general('language'))

    key = (detector, recognizer, unified, language)
    with _request_pipelines_lock:
        if key not in _request_pipelines:
            _request_pipelines[key] = build_pipeline(
                detector, recognizer, unified, config.get_engine,
                language,
                config.get_general('crop_padding_mode'),
                config.get_general('crop_padding_ratio'),
            )
        return _request_pipelines[key]


def user_input_thread_run():
    if sys.platform == 'win32':
        import msvcrt
        get_single_keypress = lambda: msvcrt.getwch()
    else:
        import select
        import termios
        try:
            termios.tcgetattr(sys.stdin.fileno())
        except (termios.error, OSError, ValueError):
            return  # no interactive terminal

        def get_single_keypress():
            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd)
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, termios.cbreak)
                ready, _, _ = select.select([sys.stdin], [], [], 0.5)
                if ready:
                    return sys.stdin.read(1)
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    while not state.terminated.is_set():
        key = get_single_keypress()
        if key is None:
            continue
        if key == 't' or key == 'q':
            state.state_handlers.terminate_handler()
        elif key == 'p':
            state.state_handlers.pause_handler()
        else:
            state.state_handlers.engine_change_handler(key)


def tray_user_input_thread_run(log_buffer):
    from .tray_icon import terminate_tray_process_if_running

    while not state.terminated.is_set():
        try:
            command, payload = state.tray_result_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        except ValueError:
            break

        if command == 'terminate':
            state.state_handlers.terminate_handler()
        elif command == 'change_engine':
            state.state_handlers.engine_change_handler('s' if payload is None else payload, notify=False)
        elif command == 'toggle_pause':
            state.state_handlers.pause_handler(notify=False)
        elif command == 'capture':
            state.screenshot_request_queue.put(True)
        elif command == 'capture_area_selector':
            state.coordinate_selector_event.set()
        elif command == 'launch_config':
            from .config_editor import config_editor_main
            config_editor_process = multiprocessing.Process(target=config_editor_main)
            config_editor_process.start()
        elif command == 'launch_log_viewer':
            from .log_viewer import log_viewer_main
            log_viewer_process = multiprocessing.Process(target=log_viewer_main, args=(state.log_queue, None))
            log_viewer_process.start()
            if log_buffer:
                for record in log_buffer:
                    state.log_queue.put(record)
    terminate_tray_process_if_running(state.tray_command_queue)


def run():
    state.reset()

    state.is_bundled = getattr(sys, 'frozen', False)
    state.state_handlers = StateHandlers()
    log_buffer = collections.deque(maxlen=500) if state.is_bundled else None
    state.log_buffer = log_buffer
    tray_enabled = state.is_bundled or config.get_general('tray_icon')

    if tray_enabled:
        state.tray_result_queue = multiprocessing.Queue()
        state.tray_command_queue = multiprocessing.Queue()

    if config.get_general('list_engines'):
        list_engines()
        return

    if state.is_bundled:
        from .tray_icon import start_minimal_tray
        state.tray_enabled = tray_enabled
        tray_user_input_thread = threading.Thread(target=tray_user_input_thread_run, args=(log_buffer,), daemon=True)
        start_minimal_tray(state.tray_result_queue, state.tray_command_queue)
        tray_user_input_thread.start()

        if config.get_general('show_log_at_startup'):
            from .log_viewer import log_viewer_main
            state.log_queue = multiprocessing.Queue()
            started_event = multiprocessing.Event()
            state.log_viewer_process = multiprocessing.Process(target=log_viewer_main, args=(state.log_queue, started_event), daemon=True)
            state.log_viewer_process.start()
            started_event.wait()

        def gui_sink(msg):
            record = msg.record
            log_buffer.append(record)
            if state.log_viewer_process and state.log_viewer_process.is_alive():
                state.log_queue.put(record)
            if msg.record['level'].name == 'ERROR':
                state.tray_command_queue.put(('error', None))

        sink = gui_sink
    else:
        sink = sys.stderr

    logger_level = 'DEBUG' if config.get_general('uwu') else 'INFO'
    logger.configure(handlers=[{'sink': sink, 'format': '<green>{time:HH:mm:ss}</green> | <level>{message}</level>', 'level': logger_level}])

    logger.info(f'Starting neocr version {get_current_version()}')
    logger.info(f'Latest available version: {get_latest_version()}')
    if config.has_config:
        logger.info('Parsed config file')
    else:
        logger.warning('No config file, defaults will be used')
        if config.downloaded_config:
            logger.info(f'A default config file has been downloaded to {config.config_path}')

    if sys.platform == 'darwin':
        ensure_macos_permissions()

    if config.get_general('pause_at_startup'):
        state.paused.set()
    auto_pause = config.get_general('auto_pause')
    if auto_pause != 0:
        state.auto_pause_handler = AutopauseTimer()

    read_from = config.get_general('read_from')
    read_from_secondary = config.get_general('read_from_secondary')
    read_from_path = None
    read_from_readable = []
    write_to = config.get_general('write_to')
    directory_watcher_thread = None
    unix_socket_server = None
    unix_socket_server_thread = None
    key_combo_listener = None
    combo_pause = config.get_general('combo_pause')
    combo_engine_switch = config.get_general('combo_engine_switch')
    wayland_use_wlclipboard = config.get_general('wayland_use_wlclipboard')
    screen_capture_delay_seconds = config.get_general('screen_capture_delay_seconds')
    screen_capture_combo = config.get_general('screen_capture_combo')
    last_screenshot_time = 0
    screen_capture_on_combo = False
    delete_images = config.get_general('delete_images')

    if combo_pause != '':
        state.key_combos[combo_pause] = state.state_handlers.pause_handler
    if combo_engine_switch != '':
        state.key_combos[combo_engine_switch] = state.state_handlers.engine_change_handler

    if is_wayland and not wayland_use_wlclipboard and ('clipboard' in (read_from, read_from_secondary) or write_to == 'clipboard'):
        state.clipboard_thread = WaylandClipboardThread('clipboard' in (read_from, read_from_secondary))
        state.clipboard_thread.start()
    if 'websocket' in (read_from, read_from_secondary) or write_to == 'websocket':
        websocket_port = config.get_general('websocket_port')
        logger.info(f'Starting websocket server on port {websocket_port}')
        state.websocket_server_thread = WebsocketServerThread('websocket' in (read_from, read_from_secondary))
        state.websocket_server_thread.start()
    if 'screencapture' in (read_from, read_from_secondary) and 'obs' in (read_from, read_from_secondary):
        exit_with_error('read_from and read_from_secondary cannot both be "obs" and "screencapture" at the same time')
    if 'screencapture' in (read_from, read_from_secondary) or 'obs' in (read_from, read_from_secondary):
        if tray_enabled or screen_capture_combo != '':
            screen_capture_on_combo = True
        if screen_capture_combo != '':
            state.key_combos[screen_capture_combo] = lambda: state.screenshot_request_queue.put(True)
        if screen_capture_delay_seconds != -1:
            state.periodic_screenshot_queue = queue.Queue()
            state.screen_capture_periodic = True
        if not (screen_capture_on_combo or state.screen_capture_periodic):
            exit_with_error('tray_enabled, screen_capture_delay_seconds or screen_capture_combo need to be valid values')
    if 'screencapture' in (read_from, read_from_secondary):
        coordinate_selector_combo = config.get_general('coordinate_selector_combo')
        if coordinate_selector_combo != '':
            state.key_combos[coordinate_selector_combo] = lambda: state.coordinate_selector_event.set()
        state.screenshot_thread = ScreenshotThread()
        state.screenshot_thread.start()
        read_from_readable.append('screen capture')
    if 'obs' in (read_from, read_from_secondary):
        state.screenshot_thread = OBSScreenshotThread()
        state.screenshot_thread.start()
        read_from_readable.append('OBS screen capture')
    if 'websocket' in (read_from, read_from_secondary):
        read_from_readable.append('websocket')
    if 'unixsocket' in (read_from, read_from_secondary):
        unix_socket_server, unix_socket_server_thread = start_unix_socket_server()
        if unix_socket_server is None:
            return
        read_from_readable.append('unix socket')
    if 'clipboard' in (read_from, read_from_secondary):
        if not state.clipboard_thread:
            state.clipboard_thread = ClipboardThread()
            state.clipboard_thread.start()
        read_from_readable.append('clipboard')
    if any(i and i not in _non_path_inputs for i in (read_from, read_from_secondary)):
        if all(i and i not in _non_path_inputs for i in (read_from, read_from_secondary)):
            exit_with_error("read_from and read_from_secondary can't both be directory paths")
        read_from_path = Path(read_from) if read_from not in _non_path_inputs else Path(read_from_secondary)
        if not read_from_path.is_dir():
            exit_with_error('read_from and read_from_secondary must be either "websocket", "unixsocket", "clipboard", "screencapture", or a path to a directory')
        directory_watcher_thread = DirectoryWatcher(read_from_path)
        directory_watcher_thread.start()
        read_from_readable.append(f'directory {read_from_path}')

    state.output_result = OutputResult()

    if write_to in ('clipboard', 'websocket'):
        write_to_readable = write_to
    else:
        path = Path(write_to)
        if path.exists():
            if path.is_file():
                exit_with_error('write_to must be either "websocket", "clipboard" or a path to a directory')
        else:
            try:
                path.mkdir(parents=True, exist_ok=True)
            except Exception:
                exit_with_error(f"Couldn't create directory {write_to}")
        write_to_readable = f'directory {write_to}'

    process_queue = (any(i in ('clipboard', 'websocket', 'unixsocket') for i in (read_from, read_from_secondary)) or read_from_path or screen_capture_on_combo)

    try:
        from desktop_notifier.sync import DesktopNotifierSync
        state.notifier = DesktopNotifierSync()
    except Exception:
        state.notifier = None

    engine_instances, engine_keys = load_engines()
    state.engine_instances = engine_instances
    state.engine_keys = engine_keys

    if state.terminated.is_set():
        exit_with_error(None)
    if len(engine_keys) == 0:
        exit_with_error('No engines available! (run neocr --list-engines to see all supported engines and their requirements)')

    default_engine_setting = (config.get_general('engine') or '').strip().lower()
    secondary_engine_setting = (config.get_general('engine_secondary') or '').strip().lower()
    engine_index = 0
    engine_index_2 = -1
    if default_engine_setting:
        for i, pipeline in enumerate(engine_instances):
            if pipeline.name == default_engine_setting or (pipeline.unified is not None and pipeline.unified.name == default_engine_setting):
                engine_index = i
                break
        else:
            logger.warning("Couldn't find selected engine, using the first one in the list")
    if secondary_engine_setting:
        for i, pipeline in enumerate(engine_instances):
            if (pipeline.name == secondary_engine_setting or (pipeline.unified is not None and pipeline.unified.name == secondary_engine_setting)) \
                    and pipeline.local and pipeline.threading_support:
                engine_index_2 = i
                break
        else:
            logger.warning("Couldn't find selected secondary engine, make sure it's enabled, local and supports threading. Disabling two pass processing")
    state.engine_index = engine_index
    state.engine_index_2 = engine_index_2
    state.language = config.get_general('language')
    _sync_active_engine_config()

    if tray_enabled:
        from .tray_icon import start_full_tray
        if not state.is_bundled:
            logger.info('Starting tray icon')
        is_screenshot_thread = isinstance(state.screenshot_thread, ScreenshotThread) if state.screenshot_thread else False
        is_obs_screenshot_thread = isinstance(state.screenshot_thread, OBSScreenshotThread) if state.screenshot_thread else False
        engine_names = [p.readable_name for p in engine_instances]
        start_full_tray(state.tray_result_queue, state.tray_command_queue, engine_names, state.engine_index, state.paused.is_set(), is_screenshot_thread, is_obs_screenshot_thread)
        if not state.is_bundled:
            threading.Thread(target=tray_user_input_thread_run, args=(log_buffer,), daemon=True).start()

    if not state.is_bundled:
        signal.signal(signal.SIGINT, state.state_handlers.terminate_handler)
        threading.Thread(target=user_input_thread_run, daemon=True).start()

    if len(state.key_combos) > 0:
        try:
            from pynputfix import keyboard
            key_combo_listener = keyboard.GlobalHotKeys(state.key_combos)
            key_combo_listener.start()
        except Exception as e:
            logger.warning(f'Could not start key combo listener: {e}')

    if sys.platform == 'win32':
        event_name = 'neocr_running'
        running_event_handle = ctypes.windll.kernel32.CreateEventW(None, True, True, event_name)
        last_error = ctypes.windll.kernel32.GetLastError()
        if last_error:
            running_event_handle = None
            ERROR_ALREADY_EXISTS = 183
            if last_error == ERROR_ALREADY_EXISTS:
                logger.warning(event_name + ' event already exists (another instance might be running)')
            elif not running_event_handle:
                logger.warning(f'Failed to create {event_name} event. Error code: {last_error}')
        lock_fd = None
    else:
        lock_file = '/tmp/neocr.lock'
        lock_fd = None
        try:
            lock_fd = os.open(lock_file, os.O_CREAT | os.O_WRONLY)
            try:
                fcntl.lockf(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                os.write(lock_fd, str(os.getpid()).encode())
                os.fsync(lock_fd)
            except (IOError, OSError) as e:
                os.close(lock_fd)
                lock_fd = None
                if e.errno in (errno.EACCES, errno.EAGAIN):
                    logger.warning(lock_file + ' already exists (another instance might be running)')
                else:
                    logger.warning(f'Failed to lock {lock_file}: {e}')
        except Exception as e:
            logger.warning(f'Failed to create {lock_file}: {e}')

    def event_lock_cleanup():
        if sys.platform == 'win32':
            if running_event_handle:
                ctypes.windll.kernel32.CloseHandle(running_event_handle)
        elif lock_fd is not None:
            try:
                fcntl.lockf(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)
                os.unlink('/tmp/neocr.lock')
            except Exception:
                pass

    atexit.register(event_lock_cleanup)

    if not state.terminated.is_set():
        logger.opt(colors=True).info(f"Reading from {' and '.join(read_from_readable)}, writing to {write_to_readable} using <cyan>{engine_instances[state.engine_index].readable_name}</>{' (paused)' if state.paused.is_set() else ''}")

    while not state.terminated.is_set():
        img = None
        skip_waiting = False
        filter_text = False
        auto_pause = True
        notify = False
        request_config = None

        if process_queue:
            try:
                item = state.image_queue.get_nowait()
                if len(item) == 4:
                    img, is_screen_capture, screen_capture_properties, request = item
                    pipeline = get_or_build_request_pipeline(request or {})
                    if pipeline is None or not pipeline.available:
                        logger.warning('Ignoring request: requested engine configuration is not available')
                        continue
                    request_config = pipeline
                else:
                    img, is_screen_capture, screen_capture_properties = item
                if not state.screen_capture_periodic and is_screen_capture:
                    filter_text = True
                if is_screen_capture:
                    auto_pause = False
                notify = True
            except queue.Empty:
                pass

        if img is None and state.screen_capture_periodic:
            if (not state.paused.is_set()) and (time.monotonic() - last_screenshot_time) > screen_capture_delay_seconds:
                if state.periodic_screenshot_queue.empty() and state.screenshot_request_queue.empty():
                    state.screenshot_request_queue.put(False)
                try:
                    img, screen_capture_properties = state.periodic_screenshot_queue.get(timeout=0.5)
                    filter_text = True
                    last_screenshot_time = time.monotonic()
                except queue.Empty:
                    skip_waiting = True

        if img is not None:
            state.output_result(img, screen_capture_properties, filter_text, auto_pause, notify, request_config=request_config)
            if isinstance(img, Path) and delete_images:
                Path.unlink(img)

        if img is None and not skip_waiting:
            time.sleep(0.1)

    state.output_result.second_pass_thread.stop()
    if state.auto_pause_handler:
        state.auto_pause_handler.stop()
    if state.websocket_server_thread:
        state.websocket_server_thread.stop_server()
        state.websocket_server_thread.join()
    if state.clipboard_thread:
        if sys.platform == 'win32':
            import win32api
            import win32con
            win32api.PostThreadMessage(state.clipboard_thread.thread_id, win32con.WM_QUIT, 0, 0)
        state.clipboard_thread.join()
    if directory_watcher_thread:
        directory_watcher_thread.join()
    if unix_socket_server:
        unix_socket_server.shutdown()
        unix_socket_server_thread.join()
    if state.screenshot_thread:
        state.screenshot_thread.join()
    if key_combo_listener:
        key_combo_listener.stop()
