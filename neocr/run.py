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
import json
import multiprocessing
import os
import queue
import signal
import sys
import threading
import time
from pathlib import Path

from loguru import logger

from . import __version_string__
from .config import config
from .state import State, state
from .pipeline.pipeline import build_pipeline
from .pipeline.data_types import OcrResult
from .pipeline.settings import Settings, merge_settings
from .engines.registry import AVAILABLE_DETECTORS, AVAILABLE_MASKERS, AVAILABLE_RECOGNIZERS, AVAILABLE_UNIFIED
from .inputs.clipboard import ClipboardThread
from .inputs.directory import DirectoryWatcher
from .inputs.error import exit_with_error
from .inputs.obs import OBSScreenshotThread
from .inputs.screencapture import ScreenshotThread
from .inputs.unixsocket import start_unix_socket_server
from .inputs.wayland_clipboard import WaylandClipboardThread
from .inputs.websocket_server import WebsocketServerThread, set_active_engine_config
from .processing.handlers import StateHandlers, _sync_active_engine_config
from .processing.lookahead import Job, LookAhead
from .processing.output import AutopauseTimer, OutputResult

is_wayland = sys.platform == 'linux' and 'wayland' in os.environ.get('XDG_SESSION_TYPE', '')

_non_path_inputs = ('screencapture', 'clipboard', 'websocket', 'unixsocket', 'obs')
_engine_switch_lock = threading.Lock()


def get_current_version():
    return __version_string__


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


def convert_ncnn(names):
    """Convert engines one at a time, so that only one model is ever in memory."""
    import gc
    from .engines.registry import AVAILABLE_DETECTORS, AVAILABLE_MASKERS, AVAILABLE_RECOGNIZERS, AVAILABLE_UNIFIED
    from .pipeline.base import params_schema
    from .pipeline_manager import PipelineManager
    engines = {**AVAILABLE_DETECTORS, **AVAILABLE_RECOGNIZERS, **AVAILABLE_MASKERS, **AVAILABLE_UNIFIED}
    supported = {name: cls for name, cls in engines.items()
                 if any(param.name == 'backend' and param.choices and 'ncnn' in param.choices.values for param in params_schema(cls))}
    if not names:
        print('Engines that can run on a Vulkan GPU: ' + ', '.join(sorted(supported)))
        return
    unknown = set(names) - set(supported)
    if unknown:
        exit_with_error(f'No ncnn conversion for {", ".join(sorted(unknown))}. Supported: {", ".join(sorted(supported))}')
    manager, failed = PipelineManager(), []
    for name in names:
        try:
            engine = supported[name]({**manager.engine_config(supported[name]), 'backend': 'ncnn'})
            if not getattr(engine, 'available', False):
                raise RuntimeError('its dependencies are missing')
            del engine
            print(f'{name}: ready, set "backend = ncnn" in its parameters to use it')
        except Exception as error:
            failed.append(name)
            print(f'{name}: {error}')
        gc.collect()
    if failed:
        exit_with_error(f'Not converted: {", ".join(failed)}')


def list_engines(strict: bool = False):
    from .pipeline.base import params_schema

    missing = []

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
            evidence = getattr(cls, 'capability_evidence', {})
            if evidence:
                print(f'  {"":<16} evidence: {evidence.get("verification", "unverified")}; {evidence.get("notes", "")}')
            if not hasattr(cls, 'PARAMS'):
                missing.append(f'{kind}:{name}')
            for param in params_schema(cls):
                print(f'  {"":<16} {param.describe()}')

    show('unified', AVAILABLE_UNIFIED)
    show('detector', AVAILABLE_DETECTORS)
    show('recognizer', AVAILABLE_RECOGNIZERS)
    show('text mask', AVAILABLE_MASKERS)
    if missing:
        print(f'\nEngines missing a PARAMS schema: {", ".join(missing)}')
        if strict:
            sys.exit(1)
    elif strict:
        print('\nAll engines declare a PARAMS schema.')
    return




def apply_pipeline(name):
    """Switch the active pipeline; None toggles pause (picker 'p' shortcut)."""
    if name is None:
        state.state_handlers.pause_handler()
        return
    manager = state.pipeline_manager
    if manager is None:
        return
    pipeline = manager.get(name)
    if pipeline is None or not pipeline.available:
        logger.warning(f'Pipeline "{name}" could not be loaded')
        return
    with _engine_switch_lock:
        for i, existing in enumerate(state.engine_instances):
            if existing.name == pipeline.name:
                state.engine_index = i
                break
        else:
            state.engine_instances.append(pipeline)
            state.engine_keys.append(pipeline.name[:1].lower() or 'x')
            state.engine_index = len(state.engine_instances) - 1
    from .processing.handlers import _sync_active_engine_config
    _sync_active_engine_config()
    logger.opt(colors=True).info(f'Switched to <cyan>{pipeline.readable_name}</>')


def get_or_build_request_pipeline(request):
    """Resolve a pipeline for a per-image websocket request (lazily loaded)."""
    manager = state.pipeline_manager
    if manager is None:
        return None

    selected = {}
    for key in ('pipeline', 'detector', 'recognizer', 'unified', 'engine', 'region_detector'):
        value = request.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f'{key} must be an engine or pipeline name')
        selected[key] = (value or '').strip().lower()
    pipeline_name = selected['pipeline']
    detector, recognizer = selected['detector'], selected['recognizer']
    unified = selected['unified'] or selected['engine']
    region_detector = selected['region_detector']
    if selected['unified'] and selected['engine'] and selected['unified'] != selected['engine']:
        raise ValueError('engine and unified must select the same engine')
    if pipeline_name and any((detector, recognizer, unified, region_detector)):
        raise ValueError('Select a named pipeline or individual engines, not both')
    if unified and any((detector, recognizer, region_detector)):
        raise ValueError('A unified engine cannot be combined with other stages')
    if (detector or region_detector) and not recognizer or region_detector and not detector:
        raise ValueError('A detector requires a recognizer; a region stage also requires a line detector')
    if not pipeline_name:
        pipeline_name = unified or '+'.join(value for value in (region_detector, detector, recognizer) if value)
    language = request.get('language')
    if not pipeline_name:
        if not state.engine_instances:
            return None
        active = state.engine_instances[state.engine_index]
        if language is None or language == active.settings.language:
            return active
        pipeline_name = active.name
    return manager.get(pipeline_name, log_loading=False, language=language)


def _merge_request_settings(pipeline, request):
    """Request > pipeline settings merge; None when the request has no settings."""
    layer = request_settings_layer(request)
    if not layer:
        return None
    from .pipeline.settings import merge_settings
    return merge_settings(recommendations=pipeline.settings.values, request_layer=layer)


def request_settings_layer(request):
    """Layerable settings carried by a websocket request (validated later)."""
    layer = {}
    for key, value in (request or {}).items():
        if key in ('type', 'image', 'pipeline', 'detector', 'recognizer', 'unified', 'engine', 'region_detector', 'action',
                   'id', 'reply'):
            continue
        layer[key] = value
    return layer


def resolve_image(item):
    """The job for one entry of the image queue: its pipeline and settings, or an error."""
    image, is_screen_capture, properties, *request = item
    job = Job(image, is_screen_capture, properties, reply=(request[0] or {}).get('reply') if request else None)
    try:
        if job.cancelled:
            return job
        if request:
            job.pipeline = get_or_build_request_pipeline(request[0] or {})
            if job.pipeline is None or not job.pipeline.available:
                job.error = 'Requested pipeline is not available; check the server model/dependency log.'
                return job
            job.settings = _merge_request_settings(job.pipeline, request[0])
        elif not is_screen_capture:
            job.pipeline = state.engine_instances[state.engine_index]
        if job.settings is None:
            job.settings = _override_settings(job.pipeline)
    except Exception as error:
        job.error = str(error)
    return job


def _override_settings(pipeline=None):
    """The active or given pipeline's settings under command-line overrides; None without overrides."""
    overrides = config.processing_overrides()
    if not overrides:
        return None
    pipeline = pipeline or state.engine_instances[state.engine_index]
    return merge_settings(recommendations=pipeline.settings.values, request_layer=overrides)


def _report_error(message, reply=None):
    if reply is not None:
        reply.send({'type': 'error', 'message': message})
    elif state.websocket_server_thread:
        state.websocket_server_thread.send_text(json.dumps({'type': 'error', 'message': message}))


def user_input_thread_run():
    """Interactive pipeline picker over stdin (replaces single-letter switching)."""
    if sys.platform == 'win32':
        return  # picker requires POSIX raw mode; Windows keeps tray/hotkey switching
    from .processing.picker import run_picker_loop
    run_picker_loop(state.pipeline_manager, apply_pipeline, lambda: not state.terminated.is_set())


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
            if isinstance(payload, str):
                apply_pipeline(payload)
            else:
                state.state_handlers.engine_change_handler('s' if payload is None else payload, notify=False)
        elif command == 'toggle_pause':
            state.state_handlers.pause_handler(notify=False)
        elif command == 'capture':
            state.screenshot_request_queue.put(True)
        elif command == 'capture_area_selector':
            state.coordinate_selector_event.set()
        elif command == 'launch_config':
            from .config_editor import main as config_editor_main
            config_editor_process = multiprocessing.Process(target=config_editor_main, kwargs={'config_path': config.config_path})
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
    config.configure_cli()
    state.reset()

    state.is_bundled = getattr(sys, 'frozen', False)
    state.state_handlers = StateHandlers()
    log_buffer = collections.deque(maxlen=500) if state.is_bundled else None
    state.log_buffer = log_buffer
    tray_enabled = state.is_bundled or config.get_general('tray_icon')

    if tray_enabled:
        state.tray_result_queue = multiprocessing.Queue()
        state.tray_command_queue = multiprocessing.Queue()

    if config.get_general('convert_ncnn') is not None:
        convert_ncnn(config.get_general('convert_ncnn'))
        return
    if config.get_general('list_engines'):
        list_engines(strict=bool(config.get_general('strict')))
        return
    if config.get_general('list_pipelines'):
        from .pipeline_manager import PipelineManager
        manager = PipelineManager()
        known = manager.known_pipelines()
        loaded = manager.loaded()
        print(f'\nKnown pipelines ({len(known)}):')
        for name, descriptor in sorted(known.items()):
            marks = []
            if name in loaded:
                marks.append('loaded')
            if descriptor.named:
                marks.append('named')
            mark = f' [{", ".join(marks)}]' if marks else ''
            print(f'  {name:<28} {descriptor.readable_name()[:44]:<46}{mark}')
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
    if config.has_config:
        logger.info('Parsed config file')
    else:
        logger.warning('No config file, defaults will be used')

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

    from .pipeline_manager import PipelineManager
    state.pipeline_manager = PipelineManager()

    preload_overrides = None
    cli_pipeline = config.get_general('pipeline')
    if cli_pipeline:
        preload_overrides = [cli_pipeline]
    elif config.get_general('preload'):
        preload_overrides = [e.strip() for e in str(config.get_general('preload')).split(',') if e.strip()]
    elif config.get_general('engine'):
        preload_overrides = [config.get_general('engine')]
    elif config.get_general('recognizer'):
        preload_overrides = ['+'.join(value for value in
                            (config.get_general('detector'), config.get_general('recognizer')) if value)]
    engine_instances = state.pipeline_manager.preload(preload_overrides)
    engine_keys = [p.name[:1].lower() or 'x' for p in engine_instances]
    state.engine_instances = engine_instances
    state.engine_keys = engine_keys

    if state.terminated.is_set():
        exit_with_error(None)
    if len(engine_keys) == 0:
        exit_with_error('No engines available! (run neocr --list-engines to see all supported engines and their requirements)')

    default_engine_setting = (config.get_general('engine') or '').strip().lower() or cli_pipeline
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
    state.language = engine_instances[engine_index].settings.language
    _sync_active_engine_config()

    if tray_enabled:
        from .tray_icon import start_full_tray
        if not state.is_bundled:
            logger.info('Starting tray icon')
        is_screenshot_thread = isinstance(state.screenshot_thread, ScreenshotThread) if state.screenshot_thread else False
        is_obs_screenshot_thread = isinstance(state.screenshot_thread, OBSScreenshotThread) if state.screenshot_thread else False
        loaded_names = {name for name in state.pipeline_manager.loaded()} if state.pipeline_manager else set()
        active_name = engine_instances[state.engine_index].name if engine_instances else ''
        # named sections first, then everything else known; mark residency for lazy loading
        entries = []
        for name in state.pipeline_manager.pipeline_sections():
            entries.append((name, name in loaded_names))
        for name in sorted((n for n in state.pipeline_manager.known_pipelines() if n not in state.pipeline_manager.pipeline_sections())):
            entries.append((name, name in loaded_names))
        start_full_tray(state.tray_result_queue, state.tray_command_queue, entries, active_name, state.paused.is_set(), is_screenshot_thread, is_obs_screenshot_thread)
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
        import fcntl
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

    lookahead = LookAhead(resolve_image) if process_queue else None
    if lookahead:
        lookahead.start()
    job = None
    while not state.terminated.is_set():
        skip_waiting = False
        filter_text = False
        notify = False

        if job is None and lookahead:
            job = lookahead.next()
        if job is not None and job.cancelled:
            job = None
            continue
        if job is not None:
            if job.error is not None:
                logger.warning(f'Cannot process OCR request: {job.error}')
                _report_error(job.error, job.reply)
                job = None
                continue
            filter_text = job.is_screen_capture and not state.screen_capture_periodic
            notify = True
        elif state.screen_capture_periodic:
            if (not state.paused.is_set()) and (time.monotonic() - last_screenshot_time) > screen_capture_delay_seconds:
                if state.periodic_screenshot_queue.empty() and state.screenshot_request_queue.empty():
                    state.screenshot_request_queue.put(False)
                try:
                    image, properties = state.periodic_screenshot_queue.get(timeout=0.5)
                    job = Job(image, screen_capture_properties=properties)
                    filter_text = True
                    last_screenshot_time = time.monotonic()
                except queue.Empty:
                    skip_waiting = True

        if job is not None:
            try:
                processed = state.output_result(job.image, job.screen_capture_properties, filter_text,
                                               not job.is_screen_capture, notify, request_config=job.pipeline,
                                               request_settings=job.settings or _override_settings(job.pipeline),
                                               page=job.page, reply=job.reply)
                if isinstance(job.image, Path) and delete_images and processed:
                    Path.unlink(job.image)
            except Exception as error:
                logger.warning(f'Could not produce OCR output: {error}')
                _report_error(str(error), job.reply)
            job = None
        elif not skip_waiting:
            if lookahead:
                job = lookahead.next(timeout=.1 if state.screen_capture_periodic else .5)
            else:
                time.sleep(0.1)

    if lookahead:
        lookahead.join()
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
