"""Wayland clipboard input/output worker (ext-data-control-v1)."""

import errno
import os
import queue
import threading
import time

from ..state import state
from .error import exit_with_error


class WaylandClipboardThread(threading.Thread):
    def __init__(self, read):
        super().__init__(daemon=True)
        self.read = read
        self.display = None
        self.registry = None
        self.manager = None
        self.seat = None
        self.data_device = None
        self.globals_dict = {}
        self.copy_lock = threading.Lock()
        self.copy_queue = queue.Queue(maxsize=1)
        self.started = False

    def setup(self):
        try:
            from pywayland.client import Display
            from pywayland.protocol.wayland import WlSeat
            from ..pywayland_ext_data_control_v1 import ExtDataControlManagerV1

            self.display = Display()
            self.display.connect()

            self.registry = self.display.get_registry()
            self.registry.dispatcher['global'] = self.registry_handler
            self.display.roundtrip()

            if 'ext_data_control_manager_v1' not in self.globals_dict:
                raise OSError('ext_data_control_manager_v1 is not available')

            if 'wl_seat' not in self.globals_dict:
                raise OSError('wl_seat is not available')

            manager_id, manager_version = self.globals_dict['ext_data_control_manager_v1']
            self.manager = self.registry.bind(manager_id, ExtDataControlManagerV1, min(manager_version, 1))
            seat_id, seat_version = self.globals_dict['wl_seat']
            self.seat = self.registry.bind(seat_id, WlSeat, min(seat_version, 7))

            self.data_device = self.manager.get_data_device(self.seat)
            if self.read:
                self.data_device.dispatcher['data_offer'] = self.handle_data_offer
                self.data_device.dispatcher['selection'] = self.handle_selection
            self.display.roundtrip()
            self.started = True
        except Exception as e:
            self.cleanup()
            exit_with_error(f'Failed to setup Wayland clipboard: {e}')

    def registry_handler(self, registry, id_num, interface, version):
        self.globals_dict[interface] = (id_num, version)

    def offer_handler(self, offer, mime_type):
        if mime_type.startswith('image/'):
            offer.mime_types.append(mime_type)

    def handle_data_offer(self, data_device, offer):
        offer.mime_types = []
        offer.dispatcher['offer'] = self.offer_handler

    def handle_selection(self, data_device, offer):
        import fcntl
        import select

        if offer is None or not self.started:
            return
        if not hasattr(offer, 'mime_types') or not offer.mime_types:
            return

        preferred_order = ['image/png', 'image/bmp', 'image/tiff', 'image/jpeg', 'image/jpg', 'image/webp', 'image/gif']

        chosen_mime = None
        for mime in preferred_order:
            if mime in offer.mime_types:
                chosen_mime = mime
                break

        if not chosen_mime:
            return

        read_fd = None
        write_fd = None
        try:
            read_fd, write_fd = os.pipe()

            flags = fcntl.fcntl(read_fd, fcntl.F_GETFL)
            fcntl.fcntl(read_fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)

            offer.receive(chosen_mime, write_fd)
            self.display.flush()

            os.close(write_fd)
            write_fd = None

            img_data = bytearray()
            start_time = time.monotonic()

            while time.monotonic() - start_time < 2:
                rlist, _, _ = select.select([read_fd], [], [], 0.1)
                if not rlist:
                    continue

                try:
                    chunk = os.read(read_fd, 65536)
                    if not chunk:
                        break
                    img_data.extend(chunk)
                except BlockingIOError:
                    continue
                except (OSError, IOError) as e:
                    if e.errno != errno.EAGAIN:
                        break

            if img_data and not state.paused.is_set():
                state.image_queue.put((img_data, False, None))
        finally:
            for fd in (read_fd, write_fd):
                if fd is not None:
                    try:
                        os.close(fd)
                    except:
                        pass

    def data_source_send(self, data_source, mime_type, fd):
        try:
            os.write(fd, data_source.text)
        except:
            pass
        os.close(fd)
        data_source.text_sent.set()

    def data_source_cancelled(self, data_source):
        data_source.destroy()

    def cleanup(self):
        with self.copy_lock:
            self.started = False
            try:
                data_source = self.copy_queue.get_nowait()
                data_source.text_sent.set()
            except queue.Empty:
                pass
            if self.data_device is not None:
                try:
                    self.data_device.destroy()
                except:
                    pass
                self.data_device = None
            if self.seat is not None:
                try:
                    self.seat.destroy()
                except:
                    pass
                self.seat = None
            if self.manager is not None:
                try:
                    self.manager.destroy()
                except:
                    pass
                self.manager = None
            if self.registry is not None:
                try:
                    self.registry.destroy()
                except:
                    pass
                self.registry = None
            if self.display is not None:
                try:
                    self.display.disconnect()
                except:
                    pass
                self.display = None


    def copy_text(self, text):
        with self.copy_lock:
            if not self.started:
                return

            text_sent = threading.Event()
            data_source = self.manager.create_data_source()
            data_source.text = text.encode()
            data_source.text_sent = text_sent
            data_source.offer('text/plain')
            data_source.offer('text/plain;charset=utf-8')
            data_source.offer('TEXT')
            data_source.offer('STRING')
            data_source.offer('UTF8_STRING')
            data_source.dispatcher['send'] = self.data_source_send
            data_source.dispatcher['cancelled'] = self.data_source_cancelled

            try:
                self.copy_queue.put_nowait(data_source)
            except queue.Full:
                try:
                    self.copy_queue.get_nowait()
                except queue.Empty:
                    pass
                self.copy_queue.put_nowait(data_source)

        text_sent.wait(timeout=0.4)

    def run(self):
        import select

        self.setup()
        display_fd = self.display.get_fd()
        while not state.terminated.is_set():
            rlist, _, _ = select.select([display_fd], [], [], 0.05)
            if rlist:
                self.display.dispatch(block=True)
            try:
                data_source = self.copy_queue.get_nowait()
                self.data_device.set_selection(data_source)
                self.display.dispatch(block=True)
            except queue.Empty:
                pass
        self.cleanup()
