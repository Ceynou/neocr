"""
Interactive terminal pipeline picker (docs/specs/pipeline-management.md §3.1).

Opened on any keypress in the terminal while neocr runs. Lists every
known pipeline (named sections first, then loaded, then the rest) with
inline capability summaries. Arrow keys move, typing filters, Enter
loads (lazily when needed) and switches, Esc cancels. Runs inside the
existing stdin thread; OCR continues except during lazy builds.
"""

import sys

from loguru import logger


def _render(lines, selected, offset, height, filter_text):
    out = []
    visible = lines[offset:offset + height]
    prefix = f'  filter: {filter_text}' if filter_text else '  (type to filter, Enter=select, q/Esc=cancel)'
    out.append('\r\x1b[2K\x1b[1m' + prefix + '\x1b[0m')
    for i, line in enumerate(visible):
        marker = '\x1b[7m' if offset + i == selected else ''
        out.append('\r\x1b[2K' + marker + line[: terminal_width() - 1] + '\x1b[0m')
    return '\n'.join(out) + '\n'


def terminal_width():
    try:
        return min(shutil_get_terminal_size().columns or 80, 120)
    except Exception:
        return 80


def shutil_get_terminal_size():
    import shutil
    return shutil.get_terminal_size()


class PipelinePicker:
    """One-shot picker session over a raw terminal."""

    UP = ('\x1b[A', 'k')
    DOWN = ('\x1b[B', 'j')

    def __init__(self, manager, apply_callback):
        self.manager = manager
        self.apply_callback = apply_callback

    def open(self):
        import select
        import termios

        try:
            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd)
        except (termios.error, OSError, ValueError):
            return

        entries = self._entries()
        if not entries:
            return
        selected = 0
        offset = 0
        filter_text = ''
        height = max(4, min(20, len(entries)))
        dirty = True

        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, termios.cbreak)
            sys.stdout.write('\x1b[?25l')  # hide cursor
            while True:
                if dirty:
                    filtered = [e for e in entries if not filter_text or filter_text in e[0]]
                    if selected >= len(filtered):
                        selected = max(0, len(filtered) - 1)
                    if selected < offset:
                        offset = selected
                    if selected >= offset + height:
                        offset = selected - height + 1
                    sys.stdout.write('\n' * (height + 1) + _render(filtered, selected, offset, height, filter_text))
                    sys.stdout.flush()
                    dirty = False

                ready, _, _ = select.select([sys.stdin], [], [], 0.5)
                if not ready:
                    continue
                ch = sys.stdin.read(1)
                if ch == '\x1b':
                    seq = sys.stdin.read(2) if select.select([sys.stdin], [], [], 0.05)[0] else ''
                    if seq == '[A':
                        selected = max(0, selected - 1)
                        dirty = True
                        continue
                    if seq == '[B':
                        filtered = [e for e in entries if not filter_text or filter_text in e[0]]
                        selected = min(len(filtered) - 1, selected + 1)
                        dirty = True
                        continue
                    break  # bare Esc
                if ch in ('\r', '\n'):
                    filtered = [e for e in entries if not filter_text or filter_text in e[0]]
                    if 0 <= selected < len(filtered):
                        name = filtered[selected][2]
                        sys.stdout.write('\n')
                        self.apply_callback(name)
                    break
                if ch in ('q', '\x03'):
                    break
                if ch in ('\x7f', '\x08'):
                    filter_text = filter_text[:-1]
                    selected = 0
                    dirty = True
                    continue
                if ch.isprintable():
                    filter_text += ch
                    selected = 0
                    dirty = True
        finally:
            sys.stdout.write('\x1b[?25h')  # show cursor
            sys.stdout.write('\n' * (height + 1))
            sys.stdout.flush()
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            except termios.error:
                pass

    def _entries(self):
        loaded = self.manager.loaded()
        rows = []

        def cap_summary(pipeline):
            caps = pipeline.capabilities.readable()
            return caps if caps else 'no coordinates'

        named = self.manager.pipeline_sections()
        for name, section in sorted(named.items()):
            descriptor = self.manager.parse_section(name, section)
            if descriptor is None:
                continue
            mark = '*' if name in loaded else ' '
            rows.append((f' {mark} {name:<24} {descriptor.readable_name()[:40]:<42} [named]', name, name))

        for name in sorted(loaded):
            if name in named:
                continue
            pipeline = loaded[name]
            caps = cap_summary(pipeline)
            rows.append((f' \u25cf {name:<24} {pipeline.readable_name[:40]:<42} {caps}', name, name))

        from ..engines.registry import AVAILABLE_UNIFIED
        for name in sorted(AVAILABLE_UNIFIED):
            if name in loaded or name in named:
                continue
            rows.append((f'   {name:<24} {AVAILABLE_UNIFIED[name].readable_name[:40]:<42} unified', name, name))

        return rows


def run_picker_loop(manager, apply_callback, should_run):
    """
    Block on stdin; any key opens the picker. Replaces single-letter
    engine switching (p pauses, t/q terminate remain as shortcuts).
    """
    import select
    import termios

    try:
        fd = sys.stdin.fileno()
        termios.tcgetattr(fd)
    except (termios.error, OSError, ValueError):
        return  # no interactive terminal

    picker = PipelinePicker(manager, apply_callback)
    while should_run():
        try:
            ready, _, _ = select.select([sys.stdin], [], [], 0.5)
            if not ready:
                continue
            ch = sys.stdin.read(1)
            if ch in ('t', 'q'):
                break
            if ch == 'p':
                apply_callback(None)
                continue
            picker.open()
        except termios.error:
            break
        except Exception as e:
            logger.debug(f'picker loop: {e}')
            continue
