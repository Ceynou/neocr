"""System clipboard input worker (Windows, macOS, X11)."""

import sys
import threading
import time

from PIL import Image

from ..config import config
from ..state import state


def are_images_identical(img1, img2):
    if None in (img1, img2):
        return False

    return img1.size == img2.size and img1.mode == img2.mode and img1.tobytes() == img2.tobytes()


class ClipboardThread(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.delay_seconds = config.get_general('delay_seconds')
        self.last_update = time.monotonic()

    def normalize_macos_clipboard(self, img):
        from AppKit import NSData, NSImage, NSBitmapImageRep, NSDeviceRGBColorSpace, NSGraphicsContext, NSZeroPoint, NSZeroRect, NSCompositingOperationCopy

        ns_data = NSData.dataWithBytes_length_(img, len(img))
        ns_image = NSImage.alloc().initWithData_(ns_data)

        new_image = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
            None,
            int(ns_image.size().width),
            int(ns_image.size().height),
            8,
            4,
            True,
            False,
            NSDeviceRGBColorSpace,
            0,
            32
        )

        context = NSGraphicsContext.graphicsContextWithBitmapImageRep_(new_image)
        NSGraphicsContext.setCurrentContext_(context)

        ns_image.drawAtPoint_fromRect_operation_fraction_(
            NSZeroPoint,
            NSZeroRect,
            NSCompositingOperationCopy,
            1.0
        )

        return bytearray(new_image.TIFFRepresentation())

    def process_message(self, hwnd: int, msg: int, wparam: int, lparam: int):
        import win32clipboard
        import win32con
        import pywintypes

        WM_CLIPBOARDUPDATE = 0x031D
        timestamp = time.monotonic()
        if msg == WM_CLIPBOARDUPDATE and timestamp - self.last_update > 1 and not state.paused.is_set():
            self.last_update = timestamp
            wait_counter = 0
            while True:
                try:
                    win32clipboard.OpenClipboard()
                    break
                except pywintypes.error:
                    pass
                if wait_counter == 3:
                    return 0
                time.sleep(0.1)
                wait_counter += 1
            try:
                if win32clipboard.IsClipboardFormatAvailable(win32con.CF_BITMAP) and win32clipboard.IsClipboardFormatAvailable(win32con.CF_DIB):
                    img = win32clipboard.GetClipboardData(win32clipboard.CF_DIB)
                    state.image_queue.put((img, False, None))
            except pywintypes.error:
                pass
            try:
                win32clipboard.CloseClipboard()
            except pywintypes.error:
                pass
        return 0

    def create_window(self):
        import win32gui
        import win32api

        className = 'ClipboardHook'
        wc = win32gui.WNDCLASS()
        wc.lpfnWndProc = self.process_message
        wc.lpszClassName = className
        wc.hInstance = win32api.GetModuleHandle(None)
        class_atom = win32gui.RegisterClass(wc)
        return win32gui.CreateWindow(class_atom, className, 0, 0, 0, 0, 0, 0, 0, wc.hInstance, None)

    def run(self):
        if sys.platform == 'win32':
            import ctypes
            import win32gui
            import win32api

            hwnd = self.create_window()
            self.thread_id = win32api.GetCurrentThreadId()
            ctypes.windll.user32.AddClipboardFormatListener(hwnd)
            win32gui.PumpMessages()
        else:
            is_macos = sys.platform == 'darwin'
            if is_macos:
                import objc
                from AppKit import NSPasteboard, NSPasteboardTypeTIFF

                pasteboard = NSPasteboard.generalPasteboard()
                count = pasteboard.changeCount()
            else:
                from PIL import ImageGrab

            process_clipboard = False
            img = None

            while not state.terminated.is_set():
                if state.paused.is_set():
                    sleep_time = 0.5
                    process_clipboard = False
                else:
                    sleep_time = self.delay_seconds
                    if is_macos:
                        with objc.autorelease_pool():
                            old_count = count
                            count = pasteboard.changeCount()
                            if process_clipboard and count != old_count:
                                wait_counter = 0
                                while len(pasteboard.types()) == 0 and wait_counter < 3:
                                    time.sleep(0.1)
                                    wait_counter += 1
                                if NSPasteboardTypeTIFF in pasteboard.types():
                                    img = self.normalize_macos_clipboard(pasteboard.dataForType_(NSPasteboardTypeTIFF))
                                    state.image_queue.put((img, False, None))
                    else:
                        old_img = img
                        try:
                            img = ImageGrab.grabclipboard()
                        except:
                            pass
                        else:
                            if (process_clipboard and isinstance(img, Image.Image) and \
                                (not are_images_identical(img, old_img))):
                                state.image_queue.put((img, False, None))

                    process_clipboard = True

                if not state.terminated.is_set():
                    time.sleep(sleep_time)
