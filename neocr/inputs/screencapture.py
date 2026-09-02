"""Screen / window capture input worker (mss, Wayland shim, ScreenCaptureKit, GDI)."""

import os
import platform
import queue
import sys
import threading
import time

from PIL import Image, ImageDraw
from loguru import logger

from ..config import config
from ..screen_coordinate_picker import get_screen_selection
from ..state import state
from .error import exit_with_error

is_wayland = sys.platform == 'linux' and os.environ.get('XDG_SESSION_TYPE', '').lower() == 'wayland'

_mss_module = None


def get_mss_module():
    global _mss_module
    if _mss_module is None:
        if is_wayland:
            from ..wayland_mss_shim import MSSModuleShim
            _mss_module = MSSModuleShim()
        else:
            import mss
            _mss_module = mss
    return _mss_module


class ScreenshotThread(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        screen_capture_area = config.get_general('screen_capture_area')
        self.coordinate_selector_combo_enabled = state.is_bundled or config.get_general('tray_icon') or config.get_general('coordinate_selector_combo') != ''
        self.macos_window_tracker_instance = None
        self.windows_window_tracker_instance = None
        self.window_handle = None
        self.window_active = True
        self.window_visible = True
        self.window_closed = False
        self.window_size = None
        self.current_coordinates = None
        self.area_mask = None

        try:
            mss = get_mss_module()
            self.sct = mss.mss()
        except mss.exception.ScreenShotError as e:
            exit_with_error(f'Error initializing screenshots: {e}')

        if screen_capture_area == '':
            self.screencapture_mode = 0
        elif screen_capture_area.startswith('screen_'):
            parts = screen_capture_area.split('_')
            if len(parts) != 2 or not parts[1].isdigit():
                exit_with_error('Invalid screen_capture_area')
            screen_capture_monitor = int(parts[1])
            self.screencapture_mode = 1
        elif len(screen_capture_area.replace('_', ',').split(',')) % 4 == 0:
            self.screencapture_mode = 3
        else:
            if is_wayland:
                self.screencapture_mode = 0
            else:
                self.screencapture_mode = 2

        if self.coordinate_selector_combo_enabled:
            self.launch_coordinate_picker(True, False)

        if self.screencapture_mode != 2:
            if self.screencapture_mode == 0:
                self.launch_coordinate_picker(False, True)
            elif self.screencapture_mode == 1:
                mon = self.sct.monitors
                if len(mon) <= screen_capture_monitor:
                    exit_with_error('Invalid monitor number in screen_capture_area')
                coord_left = mon[screen_capture_monitor]['left']
                coord_top = mon[screen_capture_monitor]['top']
                coord_width = mon[screen_capture_monitor]['width']
                coord_height = mon[screen_capture_monitor]['height']
                self.sct_params = {'left': coord_left, 'top': coord_top, 'width': coord_width, 'height': coord_height}
                logger.info(f'Selected whole screen')
            elif self.screencapture_mode == 3:
                saved_rectangles = self.parse_saved_coordinates(screen_capture_area, False)
                if len(saved_rectangles) == 0:
                    exit_with_error('Invalid coordinate set(s) in screen_capture_area')
                elif len(saved_rectangles) == 1:
                    x1, y1, x2, y2 = saved_rectangles[0]['coordinates']
                    display_rectangles = f'{x1},{y1},{x2},{y2}'
                else:
                    x1, y1, x2, y2 = self.find_minimum_rectangle(saved_rectangles)
                    self.area_mask = self.generate_mask((x1, y1, x2, y2), saved_rectangles)
                    display_rectangles = '_'.join([','.join(map(str, r['coordinates'])) for r in saved_rectangles])

                logger.info(f'Selected coordinates: {display_rectangles}')
                self.current_coordinates = saved_rectangles
                self.sct_params = {'left': x1, 'top': y1, 'width': x2 - x1, 'height': y2 - y1}
        else:
            self.screen_capture_only_active_windows = config.get_general('screen_capture_only_active_windows')
            self.window_area_coordinates = None

            if sys.platform == 'darwin':
                if config.get_general('screen_capture_old_macos_api') or int(platform.mac_ver()[0].split('.')[0]) < 14:
                    self.old_macos_screenshot_api = True
                else:
                    self.old_macos_screenshot_api = False
                    self.window_stream_configuration = None
                    self.window_content_filter = None
                    self.screencapturekit_queue = queue.Queue()
                    from Quartz import CGMainDisplayID
                    CGMainDisplayID()
                import psutil
                from Quartz import CGWindowListCopyWindowInfo, kCGWindowListExcludeDesktopElements, kCGNullWindowID, kCGWindowName
                window_list = CGWindowListCopyWindowInfo(kCGWindowListExcludeDesktopElements, kCGNullWindowID)
                window_titles = []
                window_handles = []
                window_index = None
                for i, window in enumerate(window_list):
                    window_title = window.get(kCGWindowName, '')
                    if psutil.Process(window['kCGWindowOwnerPID']).name() not in ('Terminal', 'iTerm2'):
                        window_titles.append(window_title)
                        window_handles.append(window['kCGWindowNumber'])

                if screen_capture_area in window_titles:
                    window_index = window_titles.index(screen_capture_area)
                else:
                    for t in window_titles:
                        if screen_capture_area in t:
                            window_index = window_titles.index(t)
                            break

                if not window_index:
                    exit_with_error('"screen_capture_area" must be empty, "screen_N" where N is a screen number starting from 1, one or more sets of rectangle coordinates, or a window name')

                self.window_handle = window_handles[window_index]
                window_title = window_titles[window_index]

                if self.screen_capture_only_active_windows:
                    self.macos_window_tracker_instance = threading.Thread(target=self.macos_window_tracker)
                    self.macos_window_tracker_instance.start()
                logger.info(f'Selected window: {window_title}')
            elif sys.platform == 'win32':
                import ctypes
                import win32gui

                ctypes.windll.shcore.SetProcessDpiAwareness(2)
                self.window_handle, window_title = self.get_windows_window_handle(screen_capture_area)

                if not self.window_handle:
                    exit_with_error('"screen_capture_area" must be empty, "screen_N" where N is a screen number starting from 1, one or more sets of rectangle coordinates, or a window name')

                self.window_dpi = self.get_windows_window_dpi()
                self.window_visible = not win32gui.IsIconic(self.window_handle)
                self.windows_window_mfc_dc = None
                self.windows_window_save_dc = None
                self.windows_window_save_bitmap = None

                self.windows_window_tracker_instance = threading.Thread(target=self.windows_window_tracker)
                self.windows_window_tracker_instance.start()
                logger.info(f'Selected window: {window_title}')
            else:
                exit_with_error('Window capture is only currently supported on Windows, macOS and Linux + Wayland')

            screen_capture_window_area = config.get_general('screen_capture_window_area')
            if screen_capture_window_area != 'window':
                if screen_capture_window_area == '':
                    self.launch_coordinate_picker(False, False)
                elif len(screen_capture_window_area.replace('_', ',').split(',')) % 4 == 0:
                    saved_rectangles = self.parse_saved_coordinates(screen_capture_window_area, True)
                    if len(saved_rectangles) == 0:
                        exit_with_error('Invalid coordinate set(s) in screen_capture_window_area')
                    elif len(saved_rectangles) == 1:
                        x1, y1, x2, y2 = saved_rectangles[0]['coordinates']
                        display_rectangles = f'{x1},{y1},{x2},{y2}'
                    else:
                        x1, y1, x2, y2 = self.find_minimum_rectangle(saved_rectangles)
                        self.area_mask = self.generate_mask((x1, y1, x2, y2), saved_rectangles)
                        display_rectangles = '_'.join([','.join(map(str, r['coordinates'])) for r in saved_rectangles])

                    logger.info(f'Selected window coordinates: {display_rectangles}')
                    self.current_coordinates = saved_rectangles
                    self.window_area_coordinates = (x1, y1, x2, y2)
                else:
                    exit_with_error('"screen_capture_window_area" must be empty, "window" for the whole window, one or more sets of rectangle coordinates')

    def parse_saved_coordinates(self, saved_coordinates, is_window):
        result = []
        coordinate_sets = saved_coordinates.split('_')

        if not is_window:
            monitors = self.sct.monitors[1:]
        else:
            img, _ = self.take_screenshot(True)

        for coord_set in coordinate_sets:
            numbers = coord_set.split(',')

            coord_tuple = tuple(int(num) for num in numbers)
            found_monitor = None

            if not is_window:
                for monitor in monitors:
                    x1_monitor = monitor['left']
                    y1_monitor = monitor['top']
                    x2_monitor = monitor['left'] + monitor['width']
                    y2_monitor = monitor['top'] + monitor['height']
                    if (x1_monitor <= coord_tuple[0] <= x2_monitor and y1_monitor <= coord_tuple[1] <= y2_monitor
                    and x1_monitor <= coord_tuple[2] <= x2_monitor and y1_monitor <= coord_tuple[3] <= y2_monitor):
                        found_monitor = monitor
                        break
                if not found_monitor:
                    continue
            else:
                valid_coordinates = False
                x1_window = 0
                y1_window = 0
                x2_window = 0 + img.width
                y2_window = 0 + img.height
                if (x1_window <= coord_tuple[0] <= x2_window and y1_window <= coord_tuple[1] <= y2_window
                and x1_window <= coord_tuple[2] <= x2_window and y1_window <= coord_tuple[3] <= y2_window):
                    valid_coordinates = True
                if not valid_coordinates:
                    continue

            result.append({
                'coordinates': coord_tuple,
                'monitor': found_monitor
            })

        return result

    def find_minimum_rectangle(self, coordinates):
        min_x = min(r['coordinates'][0] for r in coordinates)
        min_y = min(r['coordinates'][1] for r in coordinates)
        max_x = max(r['coordinates'][2] for r in coordinates)
        max_y = max(r['coordinates'][3] for r in coordinates)

        return min_x, min_y, max_x, max_y

    def generate_mask(self, outer_rectangle, coordinates):
        x1_outer, y1_outer, x2_outer, y2_outer = outer_rectangle

        mask = Image.new('L', (x2_outer - x1_outer, y2_outer - y1_outer), 0)
        draw = ImageDraw.Draw(mask)

        for r in coordinates:
            x1, y1, x2, y2 = r['coordinates']
            adj_rect = (x1 - x1_outer, y1 - y1_outer, x2 - x1_outer, y2 - y1_outer)
            draw.rectangle(adj_rect, fill=255)

        return mask

    def get_windows_window_handle(self, window_title):
        import psutil
        import win32gui
        import win32process

        def callback(hwnd, window_title_part):
            window_title = win32gui.GetWindowText(hwnd)
            if window_title_part in window_title:
                handles.append((hwnd, window_title))
            return True

        handle = win32gui.FindWindow(None, window_title)
        if handle:
            return (handle, window_title)

        handles = []
        win32gui.EnumWindows(callback, window_title)
        for handle in handles:
            _, pid = win32process.GetWindowThreadProcessId(handle[0])
            if psutil.Process(pid).name().lower() not in ('cmd.exe', 'powershell.exe', 'windowsterminal.exe'):
                return handle

        return (None, None)

    def get_windows_window_dpi(self):
        import ctypes

        DPI_AWARENESS_UNAWARE = 0
        DPI_AWARENESS_PER_MONITOR_AWARE = 2
        DPI_AWARENESS_CONTEXT_UNAWARE_GDISCALED = ctypes.c_void_p(-5)
        dpi_awareness_context = ctypes.windll.user32.GetWindowDpiAwarenessContext(self.window_handle)
        dpi_awareness = ctypes.windll.user32.GetAwarenessFromDpiAwarenessContext(dpi_awareness_context)

        enable_manual_scaling = dpi_awareness != DPI_AWARENESS_PER_MONITOR_AWARE
        is_gdi_scaled = False

        if dpi_awareness == DPI_AWARENESS_UNAWARE:
            is_gdi_scaled = ctypes.windll.user32.AreDpiAwarenessContextsEqual(dpi_awareness_context, DPI_AWARENESS_CONTEXT_UNAWARE_GDISCALED)

        if enable_manual_scaling:
            return (ctypes.windll.user32.GetDpiForWindow(self.window_handle), is_gdi_scaled)
        else:
            return False

    def windows_window_tracker(self):
        import win32gui

        found = True
        while not state.terminated.is_set():
            found = win32gui.IsWindow(self.window_handle)
            if not found:
                break
            if self.screen_capture_only_active_windows:
                self.window_active = self.window_handle == win32gui.GetForegroundWindow()
            self.window_visible = not win32gui.IsIconic(self.window_handle)
            time.sleep(0.5)
        if not found:
            self.window_closed = True

    def capture_macos_window_screenshot(self):
        import objc
        from Quartz import CGImageGetWidth, CGImageGetHeight, CGDataProviderCopyData, CGImageGetDataProvider, CGImageGetBytesPerRow, CGWindowListCopyWindowInfo, kCGWindowListOptionIncludingWindow, CGRectMake
        from ScreenCaptureKit import SCContentFilter, SCScreenshotManager, SCShareableContent, SCStreamConfiguration, SCCaptureResolutionNominal

        def shareable_content_completion_handler(shareable_content, error):
            if error:
                self.screencapturekit_queue.put(None)
                return

            target_window = None
            for window in shareable_content.windows():
                if window.windowID() == self.window_handle:
                    target_window = window
                    break

            self.screencapturekit_queue.put(target_window)

        def capture_image_completion_handler(image, error):
            if error:
                self.screencapturekit_queue.put(None)
                return

            with objc.autorelease_pool():
                try:
                    width = CGImageGetWidth(image)
                    height = CGImageGetHeight(image)
                    raw_data = CGDataProviderCopyData(CGImageGetDataProvider(image))
                    if raw_data is None:
                        raise ValueError
                    bpr = CGImageGetBytesPerRow(image)
                    img = Image.frombuffer('RGBA', (width, height), raw_data, 'raw', 'BGRA', bpr, 1)
                    self.screencapturekit_queue.put(img)
                except:
                    self.screencapturekit_queue.put(None)

        window_list = CGWindowListCopyWindowInfo(kCGWindowListOptionIncludingWindow, self.window_handle)
        if not window_list or len(window_list) == 0:
            return None, None
        window_info = window_list[0]
        bounds = window_info.get('kCGWindowBounds')
        if not bounds:
            return None, None

        width = bounds['Width']
        height = bounds['Height']
        x = bounds['X']
        y = bounds['Y']
        current_size = (width, height)

        if self.window_size != current_size:
            SCShareableContent.getShareableContentWithCompletionHandler_(
                shareable_content_completion_handler
            )

            try:
                result = self.screencapturekit_queue.get(timeout=0.5)
            except queue.Empty:
                return None, None
            if not result:
                return None, None

            if self.window_content_filter:
                self.window_content_filter.dealloc()
            self.window_content_filter = SCContentFilter.alloc().initWithDesktopIndependentWindow_(result)

        if not self.window_stream_configuration:
            self.window_stream_configuration = SCStreamConfiguration.alloc().init()
            self.window_stream_configuration.setShowsCursor_(False)
            self.window_stream_configuration.setCaptureResolution_(SCCaptureResolutionNominal)
            self.window_stream_configuration.setIgnoreGlobalClipSingleWindow_(True)

        if self.window_size != current_size:
            self.window_stream_configuration.setSourceRect_(CGRectMake(0, 0, width, height))
            self.window_stream_configuration.setWidth_(width)
            self.window_stream_configuration.setHeight_(height)

        SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_(
            self.window_content_filter, self.window_stream_configuration, capture_image_completion_handler
        )

        try:
            return self.screencapturekit_queue.get(timeout=5), (x, y)
        except queue.Empty:
            return None, None

    def macos_window_tracker(self):
        import objc
        from Quartz import CGWindowListCopyWindowInfo, CGWindowListCreateDescriptionFromArray, kCGWindowListOptionOnScreenOnly, kCGNullWindowID, kCGWindowName

        found = True
        while found and not state.terminated.is_set():
            found = False
            is_active = False
            with objc.autorelease_pool():
                window_list = CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly, kCGNullWindowID)
                for i, window in enumerate(window_list):
                    if found and window.get(kCGWindowName, '') == 'Fullscreen Backdrop':
                        is_active = True
                        break
                    if self.window_handle == window['kCGWindowNumber']:
                        found = True
                        if i == 0 or window_list[i-1].get(kCGWindowName, '') in ('Dock', 'Color Enforcer Window'):
                            is_active = True
                            break
                if not found:
                    window_list = CGWindowListCreateDescriptionFromArray([self.window_handle])
                    if len(window_list) > 0:
                        found = True
            if found:
                self.window_active = is_active
            time.sleep(0.5)
        if not found:
            self.window_closed = True

    def take_screenshot(self, ignore_active_status):
        x = None
        y = None
        window_x = None
        window_y = None
        window_scale = 1
        if self.screencapture_mode == 2:
            if self.window_closed:
                return False, None
            if not ignore_active_status and not self.window_active:
                return None, None
            if not self.window_visible:
                return None, None
            if sys.platform == 'darwin':
                import objc
                from Quartz import CGWindowListCreateImageFromArray, kCGWindowImageBoundsIgnoreFraming, kCGWindowImageNominalResolution, CGRectNull, CGImageGetWidth, CGImageGetHeight, CGDataProviderCopyData, CGImageGetDataProvider, CGImageGetBytesPerRow, CGWindowListCopyWindowInfo, kCGWindowListOptionIncludingWindow

                with objc.autorelease_pool():
                    if self.old_macos_screenshot_api:
                        try:
                            cg_image = CGWindowListCreateImageFromArray(CGRectNull, [self.window_handle], kCGWindowImageBoundsIgnoreFraming | kCGWindowImageNominalResolution)
                            width = CGImageGetWidth(cg_image)
                            height = CGImageGetHeight(cg_image)
                            raw_data = CGDataProviderCopyData(CGImageGetDataProvider(cg_image))
                            if raw_data is None:
                                raise ValueError
                            bpr = CGImageGetBytesPerRow(cg_image)
                            img = Image.frombuffer('RGBA', (width, height), raw_data, 'raw', 'BGRA', bpr, 1)
                            window_list = CGWindowListCopyWindowInfo(kCGWindowListOptionIncludingWindow, self.window_handle)
                            if window_list:
                                bounds = window_list[0].get('kCGWindowBounds')
                                if bounds:
                                    x = bounds['X']
                                    y = bounds['Y']
                        except:
                            img = None
                    else:
                        img, image_offset = self.capture_macos_window_screenshot()
                        if image_offset:
                            x, y = image_offset
                if not img:
                    return False, None
            else:
                import ctypes
                import pywintypes
                import win32gui
                import win32api
                import win32ui

                try:
                    coord_left, coord_top, right, bottom = win32gui.GetWindowRect(self.window_handle)
                    coord_width = right - coord_left
                    coord_height = bottom - coord_top

                    if self.window_dpi:
                        MONITOR_DEFAULTTONEAREST = 2
                        MDT_EFFECTIVE_DPI = 0

                        monitor_handle = ctypes.windll.user32.MonitorFromWindow(self.window_handle, MONITOR_DEFAULTTONEAREST)
                        dpi_x = ctypes.c_uint()
                        dpi_y = ctypes.c_uint()
                        ctypes.windll.shcore.GetDpiForMonitor(monitor_handle, MDT_EFFECTIVE_DPI, ctypes.byref(dpi_x), ctypes.byref(dpi_y))

                        window_scale = dpi_x.value / self.window_dpi[0]
                        coord_width = int(coord_width / window_scale)
                        coord_height = int(coord_height / window_scale)

                    current_size = (coord_width, coord_height)
                    if self.window_size != current_size:
                        self.cleanup_window_screen_capture()

                        if self.window_dpi and self.window_dpi[1]:
                            monitor_info = win32api.GetMonitorInfo(monitor_handle)
                            hwnd_dc = win32gui.CreateDC(monitor_info['Device'], None, None)
                        else:
                            hwnd_dc = win32gui.GetWindowDC(self.window_handle)

                        self.windows_window_mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
                        self.windows_window_save_dc = self.windows_window_mfc_dc.CreateCompatibleDC()
                        self.windows_window_save_bitmap = win32ui.CreateBitmap()
                        self.windows_window_save_bitmap.CreateCompatibleBitmap(self.windows_window_mfc_dc, coord_width, coord_height)
                        self.windows_window_save_dc.SelectObject(self.windows_window_save_bitmap)

                        if self.window_dpi and self.window_dpi[1]:
                            win32gui.DeleteDC(hwnd_dc)
                        else:
                            win32gui.ReleaseDC(self.window_handle, hwnd_dc)

                    result = ctypes.windll.user32.PrintWindow(self.window_handle, self.windows_window_save_dc.GetSafeHdc(), 2)
                    bmpinfo = self.windows_window_save_bitmap.GetInfo()
                    bmpstr = self.windows_window_save_bitmap.GetBitmapBits(True)
                    img = Image.frombuffer('RGB', (bmpinfo['bmWidth'], bmpinfo['bmHeight']), bmpstr, 'raw', 'BGRX', 0, 1)

                    x = coord_left
                    y = coord_top
                except pywintypes.error:
                    return False, None

            window_x = 0
            window_y = 0
            window_size_changed = False
            if self.window_size != img.size:
                if self.window_size:
                    window_size_changed = True
                self.window_size = img.size

            if self.window_area_coordinates:
                if window_size_changed:
                    self.current_coordinates = None
                    self.window_area_coordinates = None
                    self.area_mask = None
                    logger.warning('Window size changed, discarding area selection')
                else:
                    img = img.crop(self.window_area_coordinates)
                    window_x, window_y, _, _ = self.window_area_coordinates
                    window_x *= window_scale
                    window_y *= window_scale
                    if x is not None and y is not None:
                        x += window_x
                        y += window_y
        else:
            mss = get_mss_module()
            try:
                sct_img = self.sct.grab(self.sct_params)
            except mss.exception.ScreenShotError:
                return False, None
            img = Image.frombytes('RGB', sct_img.size, sct_img.bgra, 'raw', 'BGRX')
            x = self.sct_params['left']
            y = self.sct_params['top']

        if self.area_mask:
            white_bg = Image.new('RGB', img.size, (255, 255, 255))
            img = Image.composite(img, white_bg, self.area_mask)

        return img, (x, y, self.window_handle, window_x, window_y, window_scale)

    def cleanup_window_screen_capture(self):
        if sys.platform == 'win32':
            import win32gui

            try:
                if self.windows_window_save_bitmap:
                    win32gui.DeleteObject(self.windows_window_save_bitmap.GetHandle())
                    self.windows_window_save_bitmap = None
            except:
                pass
            try:
                if self.windows_window_save_dc:
                    self.windows_window_save_dc.DeleteDC()
                    self.windows_window_save_dc = None
            except:
                pass
            try:
                if self.windows_window_mfc_dc:
                    self.windows_window_mfc_dc.DeleteDC()
                    self.windows_window_mfc_dc = None
            except:
                pass
        elif not self.old_macos_screenshot_api:
            if self.window_stream_configuration:
                self.window_stream_configuration.dealloc()
                self.window_stream_configuration = None
            if self.window_content_filter:
                self.window_content_filter.dealloc()
                self.window_content_filter = None

    def write_result(self, result, is_combo, screen_capture_properties):
        if is_combo:
            state.image_queue.put((result, True, screen_capture_properties))
        else:
            state.periodic_screenshot_queue.put((result, screen_capture_properties))

    def launch_coordinate_picker(self, init, must_return):
        if state.terminated.is_set():
            return
        if init:
            logger.info('Preloading coordinate picker')
            get_screen_selection(True, None, None, True)
            return
        monitors = self.sct.monitors[1:]
        if self.screencapture_mode != 2:
            logger.info('Launching screen coordinate picker')
            mss = get_mss_module()
            monitor_images = []
            for monitor in monitors:
                try:
                    sct_img = self.sct.grab(monitor)
                except mss.exception.ScreenShotError:
                    exit_with_error(f'Error initializing picker window')
                img = Image.frombytes('RGB', sct_img.size, sct_img.rgb)
                monitor_images.append(img)
            screen_selection = get_screen_selection((monitors, None, monitor_images), self.current_coordinates, False, self.coordinate_selector_combo_enabled)
            if not screen_selection:
                if must_return:
                    exit_with_error('Picker window was closed or an error occurred')
                else:
                    logger.warning('Picker window was closed or an error occurred, leaving settings unchanged')
                    return

            display_rectangles = None
            if len(screen_selection) == 1:
                coordinates = screen_selection[0]['coordinates']
                monitor = screen_selection[0]['monitor']

                if not coordinates:
                    coord_left = monitor['left']
                    coord_top = monitor['top']
                    coord_width = monitor['width']
                    coord_height = monitor['height']
                else:
                    x1, y1, x2, y2 = coordinates
                    coord_left = x1
                    coord_top = y1
                    coord_width = x2 - x1
                    coord_height = y2 - y1
                    display_rectangles = f'{x1},{y1},{x2},{y2}'

                self.sct_params = {'left': coord_left, 'top': coord_top, 'width': coord_width, 'height': coord_height}
                self.area_mask = None
            else:
                x1, y1, x2, y2 = self.find_minimum_rectangle(screen_selection)
                self.sct_params = {'left': x1, 'top': y1, 'width': x2 - x1, 'height': y2 - y1}
                self.area_mask = self.generate_mask((x1, y1, x2, y2), screen_selection)
                display_rectangles = '_'.join([','.join(map(str, r['coordinates'])) for r in screen_selection])

            if display_rectangles:
                logger.info(f'Selected coordinates: {display_rectangles}')
                self.current_coordinates = screen_selection
            else:
                logger.info('Selection is empty, selecting whole screen')
                self.current_coordinates = None
        else:
            self.window_area_coordinates = None
            self.area_mask = None

            if not self.window_visible:
                logger.info('Window is minimized, selecting whole window')
                self.current_coordinates = None
                return

            logger.info('Launching window coordinate picker')
            img, screen_capture_properties = self.take_screenshot(True)
            if not img:
                window_selection = False
            else:
                _, _, _, _, _, window_scale = screen_capture_properties
                window_selection = get_screen_selection((monitors, window_scale, img), self.current_coordinates, True, self.coordinate_selector_combo_enabled)
            if not window_selection:
                logger.warning('Picker window was closed or an error occurred, selecting whole window')
                self.current_coordinates = None
            else:
                display_rectangles = None
                if len(window_selection) == 1:
                    coordinates = window_selection[0]['coordinates']
                    if coordinates:
                        x1, y1, x2, y2 = coordinates
                        display_rectangles = f'{x1},{y1},{x2},{y2}'
                else:
                    x1, y1, x2, y2 = self.find_minimum_rectangle(window_selection)
                    self.area_mask = self.generate_mask((x1, y1, x2, y2), window_selection)
                    display_rectangles = '_'.join([','.join(map(str, r['coordinates'])) for r in window_selection])

                if display_rectangles:
                    logger.info(f'Selected window coordinates: {display_rectangles}')
                    self.current_coordinates = window_selection
                    self.window_area_coordinates = (x1, y1, x2, y2)
                else:
                    logger.info('Selection is empty, selecting whole window')
                    self.current_coordinates = None

    def run(self):
        if self.screencapture_mode != 2:
            try:
                mss = get_mss_module()
                self.sct = mss.mss()
            except mss.exception.ScreenShotError as e:
                exit_with_error(f'Error initializing screenshots: {e}')
        while not state.terminated.is_set():
            if state.coordinate_selector_event.is_set():
                self.launch_coordinate_picker(False, False)
                state.coordinate_selector_event.clear()

            try:
                is_combo = state.screenshot_request_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            img, screen_capture_properties = self.take_screenshot(is_combo)
            self.write_result(img, is_combo, screen_capture_properties)

            if img == False:
                exit_with_error('The window was closed or an error occurred')

        if self.screencapture_mode == 2:
            self.cleanup_window_screen_capture()
        if self.macos_window_tracker_instance:
            self.macos_window_tracker_instance.join()
        elif self.windows_window_tracker_instance:
            self.windows_window_tracker_instance.join()
