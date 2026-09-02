"""Unix domain socket input server."""

import socket
import socketserver
import sys
import threading
from pathlib import Path

from ..state import state
from .error import exit_with_error


class UnixSocketRequestHandler(socketserver.BaseRequestHandler):
    def handle(self):
        conn = self.request
        conn.settimeout(0.5)
        img = bytearray()
        magic = b'IMG_SIZE'
        try:
            img_size = sys.maxsize
            header = conn.recv(len(magic))
            if header == magic:
                size_bytes = conn.recv(8)
                if not size_bytes or len(size_bytes) < 8:
                    raise ValueError
                img_size = int.from_bytes(size_bytes)
            else:
                img.extend(header)
            bytes_received = 0
            while bytes_received < img_size:
                remaining = img_size - bytes_received
                chunk_size = min(4096, remaining)
                data = conn.recv(chunk_size)
                if not data:
                    break
                img.extend(data)
                bytes_received += len(data)
        except (TimeoutError, ValueError):
            pass

        try:
            if not state.paused.is_set() and img:
                state.image_queue.put((img, False, None))
                conn.sendall(b'True')
            else:
                conn.sendall(b'False')
        except:
            pass


def start_unix_socket_server():
    if sys.platform == 'win32':
        exit_with_error('"unixsocket" is not currently supported on Windows')
    socket_path = Path('/tmp/neocr.sock')
    if socket_path.exists():
        try:
            test_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            test_socket.connect(str(socket_path))
            test_socket.close()
            exit_with_error('Unix domain socket is already in use')
        except ConnectionRefusedError:
            socket_path.unlink()
    unix_socket_server = socketserver.ThreadingUnixStreamServer(str(socket_path), UnixSocketRequestHandler)
    unix_socket_server_thread = threading.Thread(target=unix_socket_server.serve_forever, daemon=True)
    unix_socket_server_thread.start()
    return unix_socket_server, unix_socket_server_thread
