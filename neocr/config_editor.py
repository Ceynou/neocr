import configparser
import os
import re
import inspect
import sys
import time
import importlib.resources

from .engines.registry import AVAILABLE_DETECTORS, AVAILABLE_RECOGNIZERS, AVAILABLE_UNIFIED, get_engine_class
from .pipeline.base import params_schema
from .pipeline.pipeline import OcrPipeline
from .pipeline.settings import LAYERABLE_DEFAULTS
from .pipeline_manager import PipelineManager
from .config import Config

if sys.platform == 'win32':
    import ctypes

try:
    import tkinter as tk
    from tkinter import PhotoImage, ttk, messagebox, filedialog
    editor_available = True
except:
    editor_available = False

_NAME_RE = re.compile(r'^[a-z0-9_]+$')

_CAPABILITY_FLAGS = (
    ('symbols', 'symbols'),
    ('symbol_bounding_boxes', 'symbol boxes'),
    ('words', 'words'),
    ('word_bounding_boxes', 'word boxes'),
    ('lines', 'lines'),
    ('line_bounding_boxes', 'line boxes'),
    ('paragraphs', 'paragraphs'),
    ('paragraph_bounding_boxes', 'paragraph boxes'),
    ('masks', 'masks'),
    ('classes', 'classes'),
    ('detection_confidence', 'detection confidence'),
    ('recognition_confidence', 'recognition confidence'),
)


class GlobalImport:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        caller_frame = inspect.getouterframes(inspect.currentframe())[1].frame
        collector = inspect.getargvalues(caller_frame).locals
        caller_frame.f_globals.update(collector)

class HotkeyRecorder:
    def __init__(self):
        with GlobalImport():
            from pynputfix import keyboard
        self.listener = None
        self.recording = False
        self.current_keys = set()
        self.current_pynput_keys = set()
        self.window_scale = 1
        self.popup = None
        self.on_hotkey_recorded = None
        self.cancelled = False

    def start_listener(self):
        def on_press(key):
            if not self._should_handle_event():
                return

            key_str = None
            try:
                key_str = self.listener.canonical(key).char
            except AttributeError:
                pass
            if not key_str:
                key_str = str(key)[4:]
                if key_str.endswith('_l') or key_str.endswith('_r'):
                    key_str = key_str[:-2]
                key_str = f'<{key_str}>'

            self.current_pynput_keys.add(key_str)
            self.current_keys.add(key_str)
            self._update_popup_label()

        def on_release(key):
            if not self._should_handle_event():
                return

            key_str = None
            try:
                key_str = self.listener.canonical(key).char
            except AttributeError:
                pass
            if not key_str:
                key_str = str(key)[4:]
                if key_str.endswith('_l') or key_str.endswith('_r'):
                    key_str = key_str[:-2]
                key_str = f'<{key_str}>'

            self.current_pynput_keys.discard(key_str)

            if not self.current_pynput_keys:
                self.finish_recording()

        self.listener = keyboard.Listener(
            on_press=on_press,
            on_release=on_release
        )
        self.listener.start()
        if sys.platform != 'linux':
            self.listener.wait()

    def stop_listener(self):
        self.listener.stop()
        if sys.platform != 'linux':
            self.listener.join()

    def _should_handle_event(self):
        if not self.recording:
            return False
        if not self.popup or not self.popup.winfo_exists():
            self.stop_recording()
            return False
        return True

    def start_recording(self, parent_widget):
        if self.recording:
            if self.popup:
                self.popup.focus_force()
            return

        self.recording = True
        self.current_keys = set()
        self.current_pynput_keys = set()
        self.cancelled = False

        self._create_popup_window(parent_widget)
        self._update_popup_label()
        self.popup.focus_force()

    def _create_popup_window(self, parent_widget):
        self.popup = tk.Toplevel(parent_widget)
        self.popup.title('Record Hotkey')

        width = int(300 * self.window_scale)
        height = int(100 * self.window_scale)
        self.popup.geometry(f'{width}x{height}')
        self.popup.resizable(False, False)

        self._center_popup(parent_widget, width, height)
        self._make_popup_modal(parent_widget)
        self._create_popup_content()

    def _center_popup(self, parent_widget, width, height):
        popup_x = parent_widget.winfo_rootx() + parent_widget.winfo_width() // 2 - width // 2
        popup_y = parent_widget.winfo_rooty() + parent_widget.winfo_height() // 2 - height // 2
        self.popup.geometry(f'+{popup_x}+{popup_y}')

    def _make_popup_modal(self, parent_widget):
        self.popup.transient(parent_widget)
        self.popup.grab_set()

    def _create_popup_content(self):
        self.label_var = tk.StringVar(value='Press any key combination...\n(Click to cancel)')
        self.label = ttk.Label(self.popup, textvariable=self.label_var, justify=tk.CENTER, anchor=tk.CENTER)
        self.label.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)

        for widget in [self.popup, self.label]:
            widget.bind('<Button-1>', lambda _: self.cancel_recording())

    def _update_popup_label(self):
        if self.current_keys:
            keys = sorted(self.current_keys)
            hotkey_str = '+'.join(keys)
            text = f'Current: {hotkey_str}\n(Release all keys to finish)'
        else:
            text = 'Press any key combination...\n(Click to cancel)'

        self.label_var.set(text)

    def finish_recording(self):
        if self.current_keys and not self.cancelled and self.on_hotkey_recorded:
            keys = sorted(self.current_keys)
            hotkey_str = '+'.join(keys)
            self.on_hotkey_recorded(hotkey_str)

        self.stop_recording()

    def cancel_recording(self):
        self.cancelled = True
        self.stop_recording()

    def stop_recording(self):
        self.recording = False
        self.current_keys.clear()
        self.current_pynput_keys.clear()
        if self.popup and self.popup.winfo_exists():
            self.popup.grab_release()
            self.popup.destroy()
            self.popup = None


class ConfigGUI:
    def __init__(self, root):
        self.root = root
        self.config_path = Config.config_path
        self.is_bundled = getattr(sys, 'frozen', False)

        self._setup_window()
        self._initialize_styles()

        self.widgets = {}
        self.default_values = {}
        self.tab_canvases = {}
        self.tab_scrollable_frames = {}
        self.tab_scrollbars = {}

        self.config = configparser.ConfigParser()
        self.pipeline_manager = PipelineManager()
        self.pipeline_sections_data = {}
        self.pipeline_rows = {}

        self._load_engine_names()
        self._load_categories_and_defaults()
        self._create_widgets()
        self._load_config()

    def _setup_window(self):
        self.root.title('neocr Configuration Editor')
        icon_path = importlib.resources.files(__name__).joinpath('data', 'icon.png')
        icon = PhotoImage(file=icon_path)
        self.root.iconphoto(True, icon)

        width, height = 750, 750
        window_scale = 1.0
        if sys.platform == 'win32':
            hwnd = self.root.winfo_id()
            dpi = ctypes.windll.user32.GetDpiForWindow(hwnd)
            window_scale = dpi / 96.0
            hotkey_recorder.window_scale = window_scale

        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        width = int(width * window_scale)
        height = int(height * window_scale)
        x = screen_width // 2 - width // 2
        y = screen_height // 2 - height // 2

        self.root.geometry(f'{width}x{height}+{x}+{y}')
        self.root.resizable(False, False)

    def _initialize_styles(self):
        style = ttk.Style()

        if sys.platform == 'linux':
            style.theme_use('alt')
        font_family = 'Segoe UI' if sys.platform == 'win32' else 'TkTextFont'
        style.configure('Category.TLabelframe', font=(font_family, 11, 'bold'))
        style.configure('Help.TLabel', font=(font_family, 9), foreground='gray')
        style.configure('TNotebook.Tab', padding=(10, 3))

    def _load_categories_and_defaults(self):
        self.default_values = Config.default_config
        self.general_config_options = {
            'General': [
                ('read_from', 'dropdown', 'Input source', ['clipboard', 'websocket', 'unixsocket', 'screencapture', 'obs']),
                ('read_from_secondary', 'dropdown', 'Optional secondary input source', ['', 'clipboard', 'websocket', 'unixsocket', 'screencapture', 'obs']),
                ('write_to', 'dropdown', 'Output destination', ['clipboard', 'websocket']),
                ('websocket_port', 'int', 'Websocket port'),
                ('delay_seconds', 'float', 'Check the clipboard/directory every X seconds (ignored on Windows/Wayland)'),
                ('delete_images', 'bool', 'Delete images from the folder after processing'),
                ('skip_existing_images', 'bool', 'Ignore images already in the folder when neocr starts'),
                ('pause_at_startup', 'bool', 'Pause when neocr starts'),
                ('notifications', 'bool', 'Show OS notifications with the detected text'),
                ('tray_icon', 'bool', 'Show an OS tray icon to change the engine, pause/unpause,\nchange the screen capture area selection, take a screenshot\nand launch this configuration'),
                ('show_log_at_startup', 'bool', 'Show the log viewer window when neocr starts'),
                ('auto_pause', 'float', 'Automatically pause after X seconds of inactivity (0 to disable)'),
                ('language', 'dropdown', 'Language code, used for some engines and to cleanup screen capture text', ['ja', 'en', 'zh', 'ko', 'ar', 'ru', 'el', 'he', 'th']),
                ('output_format', 'dropdown', 'Output format', ['text', 'json']),
                ('verbosity', 'int', 'Terminal/log window verbosity level:\n-2: show everything\n-1: only timestamps\n0: only errors\nGreater than 0: maximum amount of characters'),
            ],
            'Pipelines': [],
            'Screen capture': [
                ('screen_capture_area', 'special_screen_capture_area', 'Area to capture'),
                ('screen_capture_window_area', 'special_screen_capture_window_area', 'Window subsection to capture'),
                ('screen_capture_only_active_windows', 'bool', "Only capture a window while it's not in the background"),
                ('screen_capture_delay_seconds', 'float', 'Capture every X seconds (-1 to disable continuous capture)'),
                ('screen_capture_frame_stabilization', 'float', 'Wait X seconds until text is stable:\n-1: wait for two frames\n0: disable (faster, only works when text is shown all at once)'),
                ('screen_capture_line_recovery', 'bool', 'Try to recover lines missed by frame stabilization (can increase glitches)'),
                ('screen_capture_regex_filter', 'str', 'Regex filter for unwanted text'),
                ('screen_capture_wayland_persistence', 'bool', 'On Wayland, persist the session when neocr is restarted (ignored on other platforms)'),
            ],
            'OBS': [
                ('obs_host', 'str', 'OBS websocket host'),
                ('obs_port', 'int', 'OBS websocket port'),
                ('obs_password', 'str', 'OBS password (leave blank if authentication is disabled)'),
                ('obs_quality', 'int', 'JPEG quality for captured images (-1 for lossless PNG)'),
                ('obs_source_override', 'str', 'Source name to capture from (leave blank for current scene, "preview" for preview scene)'),
            ],
            'Hotkeys': [
                ('combo_pause', 'str', 'Pause/resume hotkey'),
                ('combo_engine_switch', 'str', 'OCR engine switch hotkey'),
                ('screen_capture_combo', 'str', 'Capture hotkey'),
                ('coordinate_selector_combo', 'str', 'Screen capture area selection hotkey'),
            ],
            'Processing': [
                ('join_lines', 'bool', 'Join lines without separators'),
                ('join_paragraphs', 'bool', 'Join paragraphs without separators'),
                ('line_separator', 'str', 'Custom line separator (supports special characters like \\n for a newline)'),
                ('paragraph_separator', 'str', 'Custom paragraph separator (supports special characters like \\n for a newline)'),
                ('reorder_text', 'bool', 'Regroup and reorder text. If disabled, text is shown as-is from the OCR engine'),
                ('furigana_filter', 'bool', 'Filter out furigana lines for Japanese if reorder_text is enabled'),
                ('merge_close_paragraphs', 'bool', 'If reorder_text is enabled, merge paragraphs that are close to each other in\nthe reading direction. Can be useful if there are gaps in the middle of lines,\nbut cause glitches in others'),
                ('support_center_aligned_text', 'bool', 'If reorder_text is enabled, support horizontal text that is center-aligned')
            ],
            'Advanced': [
                ('screen_capture_old_macos_api', 'bool', 'Use old macOS window screen capture API (faster, recommended for now)'),
                ('wayland_use_wlclipboard', 'bool', 'Use wl-clipboard on Wayland instead of the built-in clipboard code.\nUses more resources and steals focus. Only needed on e.g. GNOME'),
            ]
        }

    def _load_engine_names(self):
        self.unified_names = sorted(AVAILABLE_UNIFIED)
        self.detector_names = sorted(AVAILABLE_DETECTORS)
        self.recognizer_names = sorted(AVAILABLE_RECOGNIZERS)
        self.region_detector_names = sorted(
            name for name, engine_class in AVAILABLE_DETECTORS.items()
            if getattr(engine_class, 'detection_granularity', 'line') == 'region'
        )

    def _create_widgets(self):
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        if sys.platform == 'darwin':
            notebook_padding = 0
            status_bar_padding = 20
        else:
            notebook_padding = 10
            status_bar_padding = 10

        self.notebook = ttk.Notebook(main_frame)
        self.notebook.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, notebook_padding))

        self._create_category_tabs()
        self._create_buttons(main_frame)

        self.status_var = tk.StringVar()
        self.status_bar = ttk.Label(main_frame, textvariable=self.status_var,relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(status_bar_padding, 0))

        self._configure_grid_weights(main_frame)

    def _create_category_tabs(self):
        self.tabs = {}
        for category, options in self.general_config_options.items():
            tab = ttk.Frame(self.notebook)
            self.notebook.add(tab, text=category)
            self.tabs[category] = tab
            if category == 'Pipelines':
                self._create_pipelines_tab(tab)
            else:
                self._create_scrollable_tab(tab, category, options)

    def _create_scrollable_tab(self, parent, category, options):
        parent.rowconfigure(0, weight=1)
        parent.columnconfigure(0, weight=1)

        canvas = tk.Canvas(parent, highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient='vertical', command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        self.tab_canvases[category] = canvas
        self.tab_scrollable_frames[category] = scrollable_frame
        self.tab_scrollbars[category] = scrollbar

        canvas_window = canvas.create_window((0, 0), window=scrollable_frame, anchor=tk.NW, tags='scrollable_frame')
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.grid(row=0, column=0, sticky=(tk.N, tk.S, tk.E, tk.W))

        self._configure_canvas_scrolling(canvas, scrollbar, scrollable_frame, canvas_window)

        row = 0
        for option_data in options:
            row = self._create_option_widget(scrollable_frame, option_data, row, category)

        scrollable_frame.columnconfigure(1, weight=1)

        return canvas

    def _configure_canvas_scrolling(self, canvas, scrollbar, scrollable_frame, canvas_window):
        def update_scrollable_frame_height(event):
            canvas_height = event.height
            canvas_width = event.width

            scrollable_frame.update_idletasks()
            frame_height = scrollable_frame.winfo_reqheight()

            if frame_height <= canvas_height:
                scrollbar.grid_remove()
            else:
                scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S), padx=(5, 0))

            canvas.itemconfig(canvas_window, width=canvas_width, height=max(frame_height, canvas_height))
            canvas.configure(scrollregion=canvas.bbox('all'))

        def _on_mousewheel(event):
            if scrollbar.winfo_ismapped():
                canvas.yview_scroll(int(-1 * (event.delta / 120)), 'units')

        def _on_scroll(event):
            def precise_scroll_deltas(dxdy):
                deltaX = dxdy >> 16
                low = dxdy & 0xFFFF
                deltaY = low if low < 0x8000 else low - 0x10000
                return deltaX, deltaY

            if scrollbar.winfo_ismapped():
                _, delta_y = precise_scroll_deltas(event.delta)
                canvas.yview_scroll(int(-1 * (delta_y / 5)), 'units')

        def _on_enter(event):
            canvas.bind_all('<MouseWheel>', _on_mousewheel)
            if sys.platform == 'darwin':
                canvas.bind_all('<TouchpadScroll>', _on_scroll)

        def _on_leave(event):
            canvas.unbind_all('<MouseWheel>')
            if sys.platform == 'darwin':
                canvas.unbind_all('<TouchpadScroll>')

        canvas.bind('<Configure>', update_scrollable_frame_height)
        canvas.bind('<Enter>', _on_enter)
        canvas.bind('<Leave>', _on_leave)

    def _create_buttons(self, parent):
        button_frame = ttk.Frame(parent)
        button_frame.grid(row=2, column=0, columnspan=2)

        ttk.Button(button_frame, text='Save', command=self.save_config).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text='Reset to Defaults', command=self.reset_to_defaults).pack(side=tk.LEFT, padx=5)

    def _configure_grid_weights(self, main_frame):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(1, weight=1)

    def _create_option_widget(self, parent, option_data, row, category):
        if len(option_data) == 4:
            option, opt_type, help_text, dropdown_values = option_data
        else:
            option, opt_type, help_text = option_data
            dropdown_values = None

        if option == 'tray_icon' and self.is_bundled:
            return row
        if option == 'show_log_at_startup' and not self.is_bundled:
            return row

        if 'special_screen_capture' in opt_type:
            is_window_area = 'window_area' in opt_type
            return self._create_screen_capture_widget(parent, option, help_text, row, is_window_area)

        frame = self._create_option_frame(parent, row)

        ttk.Label(frame, text=f'{option}:').grid(row=0, column=0, sticky=tk.W, padx=(0, 10))

        input_frame = ttk.Frame(frame)
        input_frame.grid(row=0, column=1, sticky=(tk.W, tk.E))

        var, widget = self._create_widget_by_type(opt_type, input_frame, option, dropdown_values)

        ttk.Label(frame, text=help_text, style='Help.TLabel').grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(2, 0))

        self.widgets[option] = {
            'var': var,
            'widget': widget,
            'type': opt_type,
            'frame': frame
        }

        if option in ['read_from', 'read_from_secondary', 'write_to']:
            var.trace_add('write', lambda *_: self._update_general_state())

        self._add_option_buttons(input_frame, option, var, widget, category)

        frame.columnconfigure(1, weight=1)
        input_frame.columnconfigure(0, weight=1)

        return row + 1

    def _create_option_frame(self, parent, row):
        frame = ttk.Frame(parent, padding=5)
        frame.grid(row=row, column=0, sticky=(tk.W, tk.E), pady=2)
        return frame

    def _create_widget_by_type(self, widget_type, parent, option, dropdown_values):
        widget_creators = {
            'bool': self._create_bool_widget,
            'int': self._create_int_widget,
            'float': self._create_float_widget,
            'dropdown': self._create_dropdown_widget,
            'str': self._create_string_widget
        }

        creator = widget_creators[widget_type]
        return creator(parent, option, dropdown_values)

    def _create_bool_widget(self, parent, option, dropdown_values):
        var = tk.BooleanVar()
        widget = ttk.Checkbutton(parent, variable=var)
        widget.pack(side=tk.LEFT, fill=tk.X)
        return var, widget

    def _create_int_widget(self, parent, option, dropdown_values):
        var = tk.StringVar()
        widget = ttk.Spinbox(parent, textvariable=var, from_=-2, to=1000)
        widget.pack(side=tk.LEFT, fill=tk.X)
        return var, widget

    def _create_float_widget(self, parent, option, dropdown_values):
        var = tk.StringVar()
        widget = ttk.Spinbox(parent, textvariable=var, from_=-1.0, to=1000.0, increment=0.1, format='%.1f')
        widget.pack(side=tk.LEFT, fill=tk.X)
        return var, widget

    def _create_dropdown_widget(self, parent, option, dropdown_values):
        var = tk.StringVar()

        widget = ttk.Combobox(parent, textvariable=var, values=dropdown_values, state='readonly')
        widget.pack(side=tk.LEFT, fill=tk.X)
        return var, widget

    def _create_string_widget(self, parent, option, dropdown_values):
        var = tk.StringVar()
        widget = ttk.Entry(parent, textvariable=var)
        widget.pack(side=tk.LEFT, fill=tk.X)
        return var, widget

    def _add_option_buttons(self, input_frame, option, var, widget, category):
        if option in ['read_from', 'read_from_secondary', 'write_to']:
            ttk.Button(input_frame, text='...', width=2, command=lambda: self._open_picker(option, var)).pack(side=tk.LEFT, padx=(5, 0))
            widget.pack(expand=True)

        if category == 'Hotkeys':
            ttk.Button(input_frame, text='...', width=2, command=lambda: self._start_hotkey_recording(option)).pack(side=tk.LEFT, padx=(5, 0))
            widget.pack(expand=True)

    def _create_screen_capture_widget(self, parent, option, help_text, row, is_window_area=False):
        frame = self._create_option_frame(parent, row)

        ttk.Label(frame, text=f'{option}:').grid(row=0, column=0, sticky=tk.W, padx=(0, 10))

        input_frame = ttk.Frame(frame)
        input_frame.grid(row=0, column=1, sticky=(tk.W, tk.E))

        if is_window_area:
            dropdown_values = ['automatic selection', 'coordinates', 'entire window']
            placeholder_texts = {'coordinates': 'x1,y1,x2,y2'}
        else:
            dropdown_values = ['automatic selection', 'coordinates', 'entire screen', 'window']
            placeholder_texts = {
                'coordinates': 'x1,y1,x2,y2',
                'entire screen': '1',
                'window': 'window name'
            }

        dropdown_var = tk.StringVar()
        dropdown = ttk.Combobox(input_frame, textvariable=dropdown_var, values=dropdown_values, state='readonly')
        dropdown.pack(side=tk.LEFT, fill=tk.X)

        text_var = tk.StringVar()
        textbox = ttk.Entry(input_frame, textvariable=text_var, width=20)

        def update_textbox_visibility():
            mode = dropdown_var.get()
            if mode in placeholder_texts:
                textbox.pack(side=tk.LEFT, fill=tk.X, padx=(5, 0))
                textbox.delete(0, tk.END)
                textbox.insert(0, placeholder_texts[mode])
            else:
                textbox.pack_forget()
                text_var.set('')

        dropdown_var.trace_add('write', lambda *_: update_textbox_visibility())

        ttk.Label(frame, text=help_text, style='Help.TLabel').grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(2, 0))

        widget_type = 'special_screen_capture_window_area' if is_window_area else 'special_screen_capture_area'
        self.widgets[option] = {
            'type': widget_type,
            'dropdown_var': dropdown_var,
            'text_var': text_var,
            'frame': frame
        }

        if not is_window_area:
            dropdown_var.trace_add('write', lambda *_: self._update_screen_capture_state())

        frame.columnconfigure(1, weight=1)
        input_frame.columnconfigure(0, weight=1)

        return row + 1

    # ------------------------------------------------------------- pipelines

    def _create_pipelines_tab(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(2, weight=1)

        engines_frame = ttk.Frame(parent, padding=5)
        engines_frame.grid(row=0, column=0, sticky=(tk.W, tk.E))
        ttk.Label(engines_frame, text='engines:').grid(row=0, column=0, sticky=tk.W, padx=(0, 10))
        engines_input = ttk.Frame(engines_frame)
        engines_input.grid(row=0, column=1, sticky=(tk.W, tk.E))
        engines_var = tk.StringVar()
        engines_entry = ttk.Entry(engines_input, textvariable=engines_var)
        engines_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.widgets['engines'] = {
            'var': engines_var,
            'widget': engines_entry,
            'type': 'str',
            'frame': engines_frame
        }
        ttk.Label(engines_frame, text='Preload list (order = preload order): named pipelines, bare unified engine names or\nbare detector+recognizer pairs like "ctd+manga_ocr", comma-separated. When empty,\nsections with preload = true or the default set are loaded at launch.',
                  style='Help.TLabel').grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(2, 0))
        engines_frame.columnconfigure(1, weight=1)

        filter_frame = ttk.Frame(parent, padding=(5, 0))
        filter_frame.grid(row=1, column=0, sticky=(tk.W, tk.E))
        ttk.Label(filter_frame, text='Filter:').pack(side=tk.LEFT)
        self.pipeline_filter_var = tk.StringVar(value='')
        filter_entry = ttk.Entry(filter_frame, textvariable=self.pipeline_filter_var, width=25)
        filter_entry.pack(side=tk.LEFT, padx=(5, 8))
        ttk.Label(filter_frame, text='(empty: named pipelines + unified engines; type a substring to reveal matching pairs)',
                  style='Help.TLabel').pack(side=tk.LEFT)

        list_frame = ttk.Frame(parent)
        list_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=(5, 0))
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)

        columns = ('name', 'composition', 'capabilities', 'languages', 'preloaded')
        self.pipeline_tree = ttk.Treeview(list_frame, columns=columns, show='headings',
                                          selectmode='browse', height=8)
        headings = (('name', 'Name', 120), ('composition', 'Composition', 150),
                    ('capabilities', 'Capabilities', 160), ('languages', 'Languages', 90),
                    ('preloaded', 'Preloaded', 65))
        for column_id, text, width in headings:
            self.pipeline_tree.heading(column_id, text=text)
            self.pipeline_tree.column(column_id, width=width, anchor=tk.W,
                                      stretch=(column_id == 'capabilities'))
        list_scrollbar = ttk.Scrollbar(list_frame, orient='vertical', command=self.pipeline_tree.yview)
        self.pipeline_tree.configure(yscrollcommand=list_scrollbar.set)
        self.pipeline_tree.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        list_scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S), padx=(5, 0))
        self.pipeline_tree.bind('<<TreeviewSelect>>', self._on_pipeline_select)

        button_frame = ttk.Frame(list_frame)
        button_frame.grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(5, 0))
        self.pipeline_buttons = {
            'add': ttk.Button(button_frame, text='Add', command=self._add_pipeline),
            'edit': ttk.Button(button_frame, text='Edit', command=self._edit_pipeline),
            'delete': ttk.Button(button_frame, text='Delete', command=self._delete_pipeline),
            'duplicate': ttk.Button(button_frame, text='Duplicate', command=self._duplicate_pipeline),
        }
        for button in self.pipeline_buttons.values():
            button.pack(side=tk.LEFT, padx=(0, 5))

        capabilities_frame = ttk.LabelFrame(parent, text='Capabilities', padding=5)
        capabilities_frame.grid(row=3, column=0, sticky=(tk.W, tk.E), padx=5, pady=5)
        capabilities_frame.columnconfigure(0, weight=1)
        caps_background = ttk.Style().lookup('TFrame', 'background') or self.root.cget('background')
        self.pipeline_caps_text = tk.Text(capabilities_frame, height=7, wrap='word',
                                          state='disabled', background=caps_background,
                                          relief='flat')
        self.pipeline_caps_text.grid(row=0, column=0, sticky=(tk.W, tk.E))

        params_frame = ttk.LabelFrame(parent, text='Engine parameters', padding=5)
        params_frame.grid(row=4, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=(0, 5))
        params_frame.columnconfigure(0, weight=1)
        params_frame.rowconfigure(0, weight=1)
        param_columns = ('engine', 'param', 'type', 'default', 'constraints', 'help')
        self.pipeline_params_tree = ttk.Treeview(params_frame, columns=param_columns,
                                                 show='headings', height=6)
        param_headings = (('engine', 'Engine', 95), ('param', 'Parameter', 95),
                          ('type', 'Type', 45), ('default', 'Default', 80),
                          ('constraints', 'Choices/Range', 130), ('help', 'Help', 180))
        for column_id, text, width in param_headings:
            self.pipeline_params_tree.heading(column_id, text=text)
            self.pipeline_params_tree.column(column_id, width=width, anchor=tk.W,
                                             stretch=(column_id == 'help'))
        params_scrollbar = ttk.Scrollbar(params_frame, orient='vertical',
                                         command=self.pipeline_params_tree.yview)
        self.pipeline_params_tree.configure(yscrollcommand=params_scrollbar.set)
        self.pipeline_params_tree.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        params_scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S), padx=(5, 0))
        self.pipeline_params_buttons = ttk.Frame(params_frame)
        self.pipeline_params_buttons.grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(5, 0))

        self.pipeline_filter_var.trace_add('write', lambda *_: self._refresh_pipeline_list())

    def _refresh_pipeline_list(self):
        previously_selected = self.pipeline_tree.selection()
        keep_name = previously_selected[0] if previously_selected else None

        self.pipeline_tree.delete(*self.pipeline_tree.get_children())
        self.pipeline_rows = {}

        rows = []
        for name, section in self.pipeline_sections_data.items():
            descriptor = self.pipeline_manager.parse_section(name, section)
            rows.append((name, descriptor))

        filter_text = self.pipeline_filter_var.get().strip().lower()
        if filter_text:
            known = self.pipeline_manager.known_pipelines()
            for name in sorted(known):
                if name in self.pipeline_sections_data:
                    continue
                if filter_text in name:
                    rows.append((name, known[name]))
        else:
            for name in self.unified_names:
                if name in self.pipeline_sections_data:
                    continue
                rows.append((name, self.pipeline_manager.resolve(name)))

        preload_set = set(self._current_preload_names())
        for name, descriptor in rows:
            composition = self._composition_string(descriptor)
            if descriptor is None:
                capabilities = '(invalid)'
                languages = ''
            else:
                capabilities = self._truncate(self._pipeline_capabilities_info(descriptor)[0].readable(), 38)
                languages = self._pipeline_languages(descriptor)
            preloaded = 'yes' if name in preload_set else ''
            self.pipeline_tree.insert('', 'end', iid=name,
                                      values=(name, composition, capabilities, languages, preloaded))
            self.pipeline_rows[name] = descriptor

        if keep_name and self.pipeline_tree.exists(keep_name):
            self.pipeline_tree.selection_set(keep_name)
            self.pipeline_tree.see(keep_name)
        self._update_pipeline_panels()

    def _on_pipeline_select(self, _event=None):
        self._update_pipeline_panels()

    def _update_pipeline_panels(self):
        selection = self.pipeline_tree.selection()
        name = selection[0] if selection else None
        descriptor = self.pipeline_rows.get(name) if name else None
        self._set_capabilities_text(name, descriptor)
        self._refresh_params_panel(descriptor)
        self._update_pipeline_buttons()

    def _update_pipeline_buttons(self):
        selection = self.pipeline_tree.selection()
        named = bool(selection) and selection[0] in self.pipeline_sections_data
        for key in ('edit', 'delete', 'duplicate'):
            self.pipeline_buttons[key].state(['!disabled'] if named else ['disabled'])

    def _selected_pipeline_name(self):
        selection = self.pipeline_tree.selection()
        if not selection or selection[0] not in self.pipeline_sections_data:
            return None
        return selection[0]

    def _add_pipeline(self):
        self._open_pipeline_dialog()

    def _edit_pipeline(self):
        name = self._selected_pipeline_name()
        if name:
            self._open_pipeline_dialog(name)

    def _delete_pipeline(self):
        name = self._selected_pipeline_name()
        if not name:
            return
        if not messagebox.askyesno('Delete pipeline', f'Delete the pipeline section "{name}"?'):
            return
        del self.pipeline_sections_data[name]
        self._refresh_pipeline_list()

    def _duplicate_pipeline(self):
        name = self._selected_pipeline_name()
        if not name:
            return
        new_name = f'{name}_copy'
        counter = 2
        while new_name in self.pipeline_sections_data:
            new_name = f'{name}_copy{counter}'
            counter += 1
        self.pipeline_sections_data[new_name] = dict(self.pipeline_sections_data[name])
        self._refresh_pipeline_list()
        if self.pipeline_tree.exists(new_name):
            self.pipeline_tree.selection_set(new_name)
            self.pipeline_tree.see(new_name)
        self._update_pipeline_panels()

    def _open_pipeline_dialog(self, edit_name=None):
        section = dict(self.pipeline_sections_data.get(edit_name, {})) if edit_name else {}

        dialog = tk.Toplevel(self.root)
        dialog.title('Edit pipeline' if edit_name else 'Add pipeline')
        dialog.transient(self.root)
        dialog.resizable(False, False)
        dialog.geometry(f'+{self.root.winfo_rootx() + 60}+{self.root.winfo_rooty() + 40}')

        body = ttk.Frame(dialog, padding=10)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(1, weight=1)

        row = 0
        ttk.Label(body, text='name:').grid(row=row, column=0, sticky=tk.W, pady=2, padx=(0, 10))
        if edit_name:
            ttk.Label(body, text=edit_name).grid(row=row, column=1, sticky=tk.W, pady=2)
            name_var = None
        else:
            name_var = tk.StringVar()
            ttk.Entry(body, textvariable=name_var).grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1

        def add_combobox(label, values, current):
            nonlocal row
            ttk.Label(body, text=label).grid(row=row, column=0, sticky=tk.W, pady=2, padx=(0, 10))
            var = tk.StringVar(value=current)
            combobox = ttk.Combobox(body, textvariable=var, values=[''] + values, state='readonly')
            combobox.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
            row += 1
            return var, combobox

        unified_var, unified_combobox = add_combobox('unified:', self.unified_names, str(section.get('unified') or ''))
        region_var, region_combobox = add_combobox('region_detector:', self.region_detector_names, str(section.get('region_detector') or ''))
        detector_var, detector_combobox = add_combobox('detector:', self.detector_names, str(section.get('detector') or ''))
        recognizer_var, recognizer_combobox = add_combobox('recognizer:', self.recognizer_names, str(section.get('recognizer') or ''))

        def refresh_exclusion():
            unified_set = bool(unified_var.get())
            if unified_set:
                region_var.set('')
                detector_var.set('')
                recognizer_var.set('')
            others_set = bool(region_var.get() or detector_var.get() or recognizer_var.get())
            if others_set:
                unified_var.set('')
            for combobox in (region_combobox, detector_combobox, recognizer_combobox):
                combobox.state(['disabled'] if unified_set else ['!disabled'])
            unified_combobox.state(['disabled'] if others_set else ['!disabled'])

        for var in (unified_var, region_var, detector_var, recognizer_var):
            var.trace_add('write', lambda *_: refresh_exclusion())
        refresh_exclusion()

        preload_var = tk.BooleanVar(value=self._as_bool(section.get('preload', False)))
        ttk.Checkbutton(body, text='preload', variable=preload_var).grid(row=row, column=0, sticky=tk.W, pady=2)
        row += 1

        ttk.Separator(body, orient='horizontal').grid(row=row, column=0, columnspan=2,
                                                      sticky=(tk.W, tk.E), pady=(8, 4))
        row += 1
        ttk.Label(body, text='Setting overrides (values equal to the defaults are not written to the file):',
                  style='Help.TLabel').grid(row=row, column=0, columnspan=2, sticky=tk.W)
        row += 1

        overrides_frame = ttk.Frame(body)
        overrides_frame.grid(row=row, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(4, 0))
        override_vars = {}
        for index, (key, default) in enumerate(LAYERABLE_DEFAULTS.items()):
            cell = ttk.Frame(overrides_frame, padding=2)
            cell.grid(row=index // 2, column=index % 2, sticky=(tk.W, tk.E), padx=4)
            if isinstance(default, bool):
                var = tk.BooleanVar(value=self._as_bool(section[key]) if key in section else bool(default))
                ttk.Checkbutton(cell, text=key, variable=var).pack(side=tk.TOP, anchor=tk.W)
                override_vars[key] = ('bool', var, bool(default))
            else:
                ttk.Label(cell, text=f'{key}:').pack(side=tk.TOP, anchor=tk.W)
                var = tk.StringVar(value=str(section[key]) if key in section else str(default))
                ttk.Entry(cell, textvariable=var, width=18).pack(side=tk.TOP, fill=tk.X)
                override_vars[key] = ('entry', var, default)

        def close():
            dialog.destroy()

        def on_ok():
            name = name_var.get().strip().lower() if name_var is not None else edit_name
            if not _NAME_RE.match(name):
                messagebox.showerror('Invalid name', 'Pipeline names must match [a-z0-9_]+', parent=dialog)
                return
            if name != edit_name and name in self.pipeline_sections_data:
                messagebox.showerror('Duplicate name', f'A pipeline named "{name}" already exists', parent=dialog)
                return

            unified = unified_var.get()
            region_detector = region_var.get()
            detector = detector_var.get()
            recognizer = recognizer_var.get()

            if not unified and not recognizer:
                messagebox.showerror('Invalid pipeline', 'A pipeline needs a unified engine or a recognizer', parent=dialog)
                return
            if region_detector and not detector:
                messagebox.showerror('Invalid pipeline', 'region_detector requires a line detector', parent=dialog)
                return
            if region_detector and detector:
                detector_class = AVAILABLE_DETECTORS.get(detector)
                if detector_class is not None and getattr(detector_class, 'detection_granularity', 'line') == 'region':
                    messagebox.showerror('Invalid pipeline', f'{detector} is a region-level detector and cannot serve as the line detector in a cascade', parent=dialog)
                    return

            new_section = {}
            if unified:
                new_section['unified'] = unified
            else:
                if region_detector:
                    new_section['region_detector'] = region_detector
                if detector:
                    new_section['detector'] = detector
                new_section['recognizer'] = recognizer
            if preload_var.get():
                new_section['preload'] = 'true'
            for key, (kind, var, default) in override_vars.items():
                if kind == 'bool':
                    if var.get() != default:
                        new_section[key] = 'true' if var.get() else 'false'
                else:
                    text = var.get().strip()
                    if text and text != str(default):
                        new_section[key] = text

            if self.pipeline_manager.parse_section(name, new_section) is None:
                messagebox.showerror('Invalid pipeline', 'The resulting [pipeline.%s] section would be invalid' % name, parent=dialog)
                return

            if edit_name is not None and edit_name != name:
                self.pipeline_sections_data = {
                    (name if key == edit_name else key): (new_section if key == edit_name else value)
                    for key, value in self.pipeline_sections_data.items()
                }
            else:
                self.pipeline_sections_data[name] = new_section

            self._refresh_pipeline_list()
            if self.pipeline_tree.exists(name):
                self.pipeline_tree.selection_set(name)
                self.pipeline_tree.see(name)
            self._update_pipeline_panels()
            close()

        button_frame = ttk.Frame(body)
        button_frame.grid(row=row + 1, column=0, columnspan=2, sticky=tk.E, pady=(10, 0))
        ttk.Button(button_frame, text='OK', command=on_ok).pack(side=tk.RIGHT, padx=(5, 0))
        ttk.Button(button_frame, text='Cancel', command=close).pack(side=tk.RIGHT)

    def _current_preload_names(self):
        engines_widget = self.widgets.get('engines')
        text = engines_widget['var'].get() if engines_widget else ''
        names = [entry.strip() for entry in text.split(',') if entry.strip()]
        if names:
            return names
        flagged = sorted(name for name, section in self.pipeline_sections_data.items()
                         if self._as_bool(section.get('preload')))
        if flagged:
            return flagged
        try:
            return self.pipeline_manager._default_set()
        except Exception:
            return []

    def _composition_string(self, descriptor):
        if descriptor is None:
            return '(invalid section)'
        if descriptor.unified:
            return f'unified: {descriptor.unified}'
        if descriptor.region_detector:
            detector_part = descriptor.detector or '?'
            recognizer_part = descriptor.recognizer or '?'
            return f'{descriptor.region_detector} → {detector_part} + {recognizer_part}'
        if descriptor.detector:
            return f'{descriptor.detector} + {descriptor.recognizer}'
        if descriptor.recognizer:
            return f'{descriptor.recognizer} (whole image)'
        return '(invalid section)'

    def _descriptor_engines(self, descriptor):
        entries = []
        if descriptor is None:
            return entries
        if descriptor.region_detector and descriptor.region_detector in AVAILABLE_DETECTORS:
            entries.append(('region detector', descriptor.region_detector, AVAILABLE_DETECTORS[descriptor.region_detector]))
        if descriptor.detector and descriptor.detector in AVAILABLE_DETECTORS:
            entries.append(('detector', descriptor.detector, AVAILABLE_DETECTORS[descriptor.detector]))
        if descriptor.recognizer and descriptor.recognizer in AVAILABLE_RECOGNIZERS:
            entries.append(('recognizer', descriptor.recognizer, AVAILABLE_RECOGNIZERS[descriptor.recognizer]))
        if descriptor.unified and descriptor.unified in AVAILABLE_UNIFIED:
            entries.append(('unified', descriptor.unified, AVAILABLE_UNIFIED[descriptor.unified]))
        return entries

    def _pipeline_capabilities_info(self, descriptor):
        engines = self._descriptor_engines(descriptor)
        classes_by_role = {role: engine_class for role, _, engine_class in engines}
        unified_class = classes_by_role.get('unified')
        region_class = classes_by_role.get('region detector')
        detector_class = classes_by_role.get('detector')
        recognizer_class = classes_by_role.get('recognizer')

        if unified_class is not None:
            capabilities = unified_class.capabilities
        elif region_class is not None and recognizer_class is not None:
            capabilities = OcrPipeline._cascade_capabilities(region_class, detector_class, recognizer_class)
        elif recognizer_class is not None:
            capabilities = OcrPipeline._merged_capabilities(detector_class, recognizer_class)
        elif detector_class is not None:
            capabilities = OcrPipeline._merged_capabilities(detector_class, None)
        else:
            capabilities = OcrPipeline._merged_capabilities(None, None)

        languages = self._pipeline_languages(descriptor)
        local = all(engine_class.local for _, _, engine_class in engines) if engines else True
        threading = all(engine_class.threading_support for _, _, engine_class in engines) if engines else True
        return capabilities, languages, local, threading

    def _pipeline_languages(self, descriptor):
        engines = self._descriptor_engines(descriptor)
        return self._intersect_languages([engine_class.languages for _, _, engine_class in engines])

    @staticmethod
    def _intersect_languages(language_lists):
        result = None
        for languages in language_lists:
            values = list(languages) if languages else ['*']
            if '*' in values:
                continue
            result = set(values) if result is None else (result & set(values))
        if not result:
            return '*'
        return ', '.join(sorted(result))

    def _capabilities_text(self, name, descriptor):
        if not name:
            return 'Select a pipeline to see its merged capabilities (computed without loading weights).'
        if descriptor is None:
            return (f'{name}: invalid pipeline section.\n'
                    'A section needs either a unified engine or a recognizer;\n'
                    'region_detector additionally requires a line detector.')
        lines = [f'{name} — {self._composition_string(descriptor)}']
        complete = bool(descriptor.unified or descriptor.recognizer)
        if complete:
            capabilities, languages, local, threading = self._pipeline_capabilities_info(descriptor)
            lines.append('capabilities:')
            flags = [f'{label}: {"yes" if getattr(capabilities, attribute) else "no"}'
                     for attribute, label in _CAPABILITY_FLAGS]
            for index in range(0, len(flags), 3):
                lines.append('  ' + ' | '.join(flags[index:index + 3]))
            lines.append(f'languages: {languages}')
            lines.append(f'{"local" if local else "remote"} | threading support: {"yes" if threading else "no"}')
        else:
            lines.append('Composition incomplete (no unified engine and no recognizer); per-engine capabilities:')
            engines = self._descriptor_engines(descriptor)
            if not engines:
                lines.append('  (no known engines referenced in this section)')
            for role, engine_name, engine_class in engines:
                lines.append(f'  {engine_name} ({role}): {engine_class.capabilities.readable()}')
                lines.append(f'    languages: {engine_class.language_string()} | '
                             f'{"local" if engine_class.local else "remote"} | '
                             f'threading: {"yes" if engine_class.threading_support else "no"}')
        if name in self.pipeline_sections_data:
            lines.append(f'preload = {"true" if self._as_bool(self.pipeline_sections_data[name].get("preload")) else "false"}')
        return '\n'.join(lines)

    def _set_capabilities_text(self, name, descriptor):
        text = self._capabilities_text(name, descriptor)
        self.pipeline_caps_text.configure(state='normal')
        self.pipeline_caps_text.delete('1.0', tk.END)
        self.pipeline_caps_text.insert('1.0', text)
        self.pipeline_caps_text.configure(state='disabled')

    def _refresh_params_panel(self, descriptor):
        self.pipeline_params_tree.delete(*self.pipeline_params_tree.get_children())
        for widget in self.pipeline_params_buttons.winfo_children():
            widget.destroy()
        if descriptor is None:
            ttk.Label(self.pipeline_params_buttons,
                      text='Select a valid pipeline to see its engine parameters.',
                      style='Help.TLabel').pack(side=tk.LEFT)
            return

        for role, engine_name, engine_class in self._descriptor_engines(descriptor):
            schema = params_schema(engine_class)
            if not schema:
                self.pipeline_params_tree.insert('', 'end', values=(
                    engine_name, '(no parameters)', '', '', '', role))
            for param in schema:
                if param.choices is not None:
                    constraints = ', '.join(param.choices.values)
                elif param.min is not None or param.max is not None:
                    lower = param.min if param.min is not None else '-inf'
                    upper = param.max if param.max is not None else 'inf'
                    constraints = f'{lower}..{upper}'
                else:
                    constraints = ''
                self.pipeline_params_tree.insert('', 'end', values=(
                    engine_name, param.name, param.type.__name__,
                    '' if param.default is None else str(param.default),
                    constraints, param.help or ''))
            if engine_class.config_entry is not None:
                kind = 'unified' if role == 'unified' else ('detector' if role in ('detector', 'region detector') else 'recognizer')
                ttk.Button(self.pipeline_params_buttons, text=f'Edit {engine_name}...',
                           command=lambda n=engine_name, k=kind: self._open_engine_params_dialog(n, k)
                           ).pack(side=tk.LEFT, padx=(0, 5))

    def _open_engine_params_dialog(self, engine_name, kind):
        engine_class = get_engine_class(engine_name, kind)
        if engine_class is None:
            return
        section_name = engine_class.config_entry or engine_class.name
        schema = params_schema(engine_class)

        variant_choices = []
        for param in schema:
            if param.name in ('size', 'variant') and param.choices is not None:
                variant_choices = list(param.choices.values)
                break

        dialog = tk.Toplevel(self.root)
        dialog.title(f'{engine_name} parameters')
        dialog.transient(self.root)
        dialog.resizable(False, False)
        dialog.geometry(f'+{self.root.winfo_rootx() + 60}+{self.root.winfo_rooty() + 40}')

        body = ttk.Frame(dialog, padding=10)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(1, weight=1)

        ttk.Label(body, text=f'Engine section: [{section_name}]').grid(
            row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 4))

        row = 1
        variant_var = None
        if variant_choices:
            ttk.Label(body, text='Edit values for:').grid(row=row, column=0, sticky=tk.W, pady=2, padx=(0, 10))
            variant_var = tk.StringVar(value='(base)')
            variant_combobox = ttk.Combobox(body, textvariable=variant_var,
                                            values=['(base)'] + variant_choices, state='readonly')
            variant_combobox.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
            row += 1
            ttk.Label(body, text='"(base)" edits [%s]; a variant edits [(%s).<variant>] storing only values\nthat differ from the base section. Only non-default values are written.'
                      % (section_name, section_name), style='Help.TLabel').grid(
                row=row, column=0, columnspan=2, sticky=tk.W, pady=(0, 6))
            row += 1

        form_container = ttk.Frame(body)
        form_container.grid(row=row, column=0, columnspan=2, sticky=(tk.W, tk.E))
        form_container.columnconfigure(1, weight=1)
        row += 1

        param_vars = {}

        def current_variant():
            return variant_var.get() if variant_var is not None else '(base)'

        def rebuild_form():
            for widget in form_container.winfo_children():
                widget.destroy()
            param_vars.clear()
            variant = current_variant()
            extra = None if variant == '(base)' else f'{section_name}.{variant}'
            effective = self._effective_engine_values(engine_class, section_name, extra)
            for index, param in enumerate(schema):
                ttk.Label(form_container, text=f'{param.name}:').grid(
                    row=index, column=0, sticky=tk.W, pady=1, padx=(0, 10))
                value = effective.get(param.name, param.default)
                if param.type is bool:
                    var = tk.BooleanVar(value=bool(value))
                    widget = ttk.Checkbutton(form_container, variable=var)
                elif param.choices is not None:
                    var = tk.StringVar(value=str(value if value is not None else ''))
                    widget = ttk.Combobox(form_container, textvariable=var,
                                          values=list(param.choices.values), state='readonly')
                elif param.type in (int, float):
                    var = tk.StringVar(value=str(value if value is not None else ''))
                    lower = param.min if param.min is not None else 0
                    upper = param.max if param.max is not None else (2 ** 31 - 1)
                    increment = 1 if param.type is int else 0.05
                    widget = ttk.Spinbox(form_container, textvariable=var,
                                         from_=lower, to=upper, increment=increment, width=12)
                else:
                    var = tk.StringVar(value=str(value if value is not None else ''))
                    widget = ttk.Entry(form_container, textvariable=var, width=20)
                widget.grid(row=index, column=1, sticky=tk.W, pady=1)
                if param.help:
                    ttk.Label(form_container, text=param.help, style='Help.TLabel').grid(
                        row=index, column=2, sticky=tk.W, padx=(10, 0))
                param_vars[param.name] = var

        if variant_var is not None:
            variant_var.trace_add('write', lambda *_: rebuild_form())
        rebuild_form()

        def close():
            dialog.destroy()

        def on_save():
            variant = current_variant()
            if variant == '(base)':
                reference = {param.name: param.default for param in schema}
                target = section_name
            else:
                reference = self._effective_engine_values(engine_class, section_name)
                target = f'{section_name}.{variant}'

            values = {}
            for param in schema:
                var = param_vars[param.name]
                if param.type is bool:
                    value = bool(var.get())
                elif param.choices is not None:
                    value = param.coerce(var.get())
                else:
                    value = param.coerce(var.get())
                if value != reference.get(param.name, param.default):
                    values[param.name] = value

            existing = self._read_config_section(target)
            schema_names = {param.name for param in schema}
            merged = {key: value for key, value in existing.items()
                      if key.lower() not in schema_names}
            merged.update({key: self._format_config_value(value) for key, value in values.items()})

            if merged:
                self.config[target] = merged
            elif self.config.has_section(target):
                self.config.remove_section(target)

            self.status_var.set(f'Engine settings updated (Save writes [{target}] to disk)')
            self._update_pipeline_panels()
            close()

        button_frame = ttk.Frame(body)
        button_frame.grid(row=row, column=0, columnspan=2, sticky=tk.E, pady=(10, 0))
        if schema:
            ttk.Button(button_frame, text='Save', command=on_save).pack(side=tk.RIGHT, padx=(5, 0))
        ttk.Button(button_frame, text='Close', command=close).pack(side=tk.RIGHT)
        if not schema:
            ttk.Label(body, text='This engine declares no parameters.',
                      style='Help.TLabel').grid(row=row - 1, column=0, columnspan=2, sticky=tk.W)

    def _effective_engine_values(self, engine_class, section_name, extra_section=None):
        base = {key.lower(): value for key, value in self._read_config_section(section_name).items()}
        if extra_section:
            base.update({key.lower(): value for key, value in self._read_config_section(extra_section).items()})
        values = {}
        for param in params_schema(engine_class):
            raw = base.get(param.name)
            if raw is None or raw == '':
                values[param.name] = param.default
            else:
                values[param.name] = param.validate(raw)
        return values

    def _read_config_section(self, name):
        for section in self.config.sections():
            if section.lower() == name.lower():
                return dict(self.config[section])
        return {}

    @staticmethod
    def _format_config_value(value):
        if isinstance(value, bool):
            return 'true' if value else 'false'
        text = str(value)
        if any(char in text for char in [' ', '\\', '\t']):
            return f'"{text}"'
        return text

    @staticmethod
    def _as_bool(value):
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ('true', '1', 'yes', 'on')

    @staticmethod
    def _truncate(text, limit):
        return text if len(text) <= limit else text[:limit - 1] + '…'

    # ------------------------------------------------------------- ui state

    def _start_hotkey_recording(self, option):
        widget_info = self.widgets[option]

        def on_hotkey_recorded(hotkey_str):
            widget_info['var'].set(hotkey_str)

        hotkey_recorder.on_hotkey_recorded = on_hotkey_recorded
        hotkey_recorder.start_recording(self.root)

    def _open_picker(self, option, var):
        folder_path = filedialog.askdirectory(
            title=f'Select directory for {option}',
            mustexist=True
        )
        if folder_path:
            var.set(folder_path)
            self._update_general_state()

    def _update_ui_state(self):
        self._update_screen_capture_state()
        self._update_general_state()

    def _is_folder_file_selected(self, option):
        directory_inputs = ['clipboard', 'websocket', 'unixsocket', 'screencapture', 'obs']

        option_val = self._get_widget_value(option)
        if option_val and option_val not in directory_inputs:
            return True

        return False

    def _update_screen_capture_state(self):
        screen_capture_area_info = self.widgets.get('screen_capture_area')
        dropdown_val = screen_capture_area_info['dropdown_var'].get()

        for option in ['screen_capture_window_area', 'screen_capture_only_active_windows']:
            widget_info = self.widgets.get(option)
            frame = widget_info.get('frame')
            frame.grid() if dropdown_val == 'window' else frame.grid_remove()

        self._update_tab_canvas_scrollregion('Screen capture')

    def _update_general_state(self):
        widget_info = self.widgets['websocket_port']
        frame = widget_info.get('frame')
        show_websocket = self._should_show_websocket_port()
        frame.grid() if show_websocket else frame.grid_remove()

        widget_info = self.widgets['delay_seconds']
        frame = widget_info.get('frame')
        show_delay = self._should_show_delay_seconds()
        frame.grid() if show_delay else frame.grid_remove()

        show_folder_options = self._is_folder_file_selected('read_from') or self._is_folder_file_selected('read_from_secondary')
        folder_options = ['delete_images', 'skip_existing_images']
        for option in folder_options: 
            widget_info = self.widgets[option]
            frame = widget_info.get('frame')
            frame.grid() if show_folder_options else frame.grid_remove()

        dropdown_options = ['read_from', 'read_from_secondary', 'write_to']
        for option in dropdown_options:
            widget_info = self.widgets[option]
            combobox = widget_info.get('widget')
            if self._is_folder_file_selected(option):
                current_value = widget_info['var'].get()
                if current_value:
                    adjusted_width = min(max(len(current_value) + 2, 18), 38)
                    combobox.configure(width=adjusted_width)
                else:
                    combobox.configure(width=18)
            else:
                combobox.configure(width=18)

        self._update_tab_canvas_scrollregion('General')

    def _should_show_websocket_port(self):
        websocket_options = ['read_from', 'read_from_secondary', 'write_to']
        for option in websocket_options:
            value = self._get_widget_value(option)
            if value == 'websocket':
                return True
        return False

    def _should_show_delay_seconds(self):
        non_delay_options = ['websocket', 'unixsocket', 'screencapture', 'obs']
        read_from_val = self._get_widget_value('read_from')
        if read_from_val not in non_delay_options:
            return True
        read_from_secondary_val = self._get_widget_value('read_from_secondary')
        if read_from_secondary_val and read_from_secondary_val not in non_delay_options:
            return True
        return False

    def _update_tab_canvas_scrollregion(self, tab_name):
        canvas = self.tab_canvases[tab_name]
        scrollable_frame = self.tab_scrollable_frames[tab_name]
        scrollable_frame.update_idletasks()
        canvas.update_idletasks()
        frame_height = scrollable_frame.winfo_reqheight()
        canvas_height = canvas.winfo_height()
        canvas_width = canvas.winfo_width()

        scrollbar = self.tab_scrollbars[tab_name]
        if frame_height <= canvas_height:
            scrollbar.grid_remove()
        else:
            scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S), padx=(5, 0))

        canvas.itemconfig('scrollable_frame', width=canvas_width, height=max(frame_height, canvas_height))
        canvas.configure(scrollregion=canvas.bbox('all'))

    # ------------------------------------------------------------- load/save

    def _load_config(self):
        # Set all widgets to default values first
        self._set_all_defaults(update_ui=False)

        if not os.path.exists(self.config_path):
            messagebox.showwarning('File Not Found', f'Config file not found at:\n{self.config_path}\nUsing defaults.')
            self.config = configparser.ConfigParser()
            self._load_pipeline_sections()
            self.status_var.set('Using default configuration')
            self._update_ui_state()
            self._refresh_pipeline_list()
            return

        try:
            self.config = configparser.ConfigParser()
            self.config.read(self.config_path, encoding='utf-8')

            if 'general' in self.config:
                for option in self.widgets:
                    if option in self.config['general']:
                        value = self.config['general'][option].strip()
                        self._set_widget_value(option, value)
            self._load_pipeline_sections()

            self.status_var.set(f'Configuration loaded from {self.config_path}')
            self._update_ui_state()
            self._refresh_pipeline_list()
        except Exception as e:
            messagebox.showerror('Error', f'Failed to load config: {str(e)}')
            self.status_var.set('Error loading configuration')
            self._refresh_pipeline_list()

    def _load_pipeline_sections(self):
        self.pipeline_sections_data = {}
        for section in self.config.sections():
            if section.lower().startswith('pipeline.'):
                name = section[len('pipeline.'):]
                if _NAME_RE.match(name):
                    self.pipeline_sections_data[name] = {
                        key.lower(): value for key, value in self.config[section].items()
                    }

    def _set_all_defaults(self, update_ui=True):
        for option in self.widgets:
            default_value = self.default_values[option]
            if isinstance(default_value, list):
                default_value = ','.join(str(entry) for entry in default_value)
            self._set_widget_value(option, str(default_value))

        if update_ui:
            self._update_ui_state()
            self.pipeline_sections_data = {}
            self._refresh_pipeline_list()
            self.status_var.set('Reset to default values')

    def _set_widget_value(self, option, value):
        widget_info = self.widgets[option]
        value = self._strip_quotes(value)

        if widget_info['type'] == 'special_screen_capture_area':
            self._set_screen_capture_value(widget_info, value)
        elif widget_info['type'] == 'special_screen_capture_window_area':
            self._set_screen_capture_window_value(widget_info, value)
        elif widget_info['type'] == 'bool':
            var = widget_info['var']
            var.set(value.lower() == 'true')
        elif widget_info['type'] == 'int':
            var = widget_info['var']
            try:
                var.set(int(value))
            except ValueError:
                var.set(self.default_values.get(option, 0))
        elif widget_info['type'] == 'float':
            var = widget_info['var']
            try:
                var.set(float(value))
            except ValueError:
                var.set(self.default_values.get(option, 0.0))
        else:
            var = widget_info['var']
            var.set(value)

    def _strip_quotes(self, value):
        if (value.startswith('"') and value.endswith('"')) or \
           (value.startswith("'") and value.endswith("'")):
            return value[1:-1]
        return value

    def _set_screen_capture_value(self, widget_info, value):
        if value == '':
            widget_info['dropdown_var'].set('automatic selection')
            widget_info['text_var'].set('')
        elif value.startswith('screen_'):
            widget_info['dropdown_var'].set('entire screen')
            try:
                screen = int(value.replace('screen_', ''))
            except ValueError:
                screen = 1
            if screen < 1:
                screen = 1
            widget_info['text_var'].set(str(screen))
        elif len(value.replace('_', ',').split(',')) % 4 == 0:
            widget_info['dropdown_var'].set('coordinates')
            widget_info['text_var'].set(value)
        else:
            widget_info['dropdown_var'].set('window')
            widget_info['text_var'].set(value)

    def _set_screen_capture_window_value(self, widget_info, value):
        if value == '':
            widget_info['dropdown_var'].set('automatic selection')
            widget_info['text_var'].set('')
        elif len(value.replace('_', ',').split(',')) % 4 == 0:
            widget_info['dropdown_var'].set('coordinates')
            widget_info['text_var'].set(value)
        else:
            widget_info['dropdown_var'].set('entire window')
            widget_info['text_var'].set('')

    def _get_widget_value(self, option):
        widget_info = self.widgets[option]

        if widget_info['type'] == 'special_screen_capture_area':
            return self._get_screen_capture_value(widget_info)
        elif widget_info['type'] == 'special_screen_capture_window_area':
            return self._get_screen_capture_window_value(widget_info)
        elif widget_info['type'] == 'bool':
            return str(widget_info['var'].get())
        elif widget_info['type'] in ['int', 'float']:
            return str(widget_info['var'].get())
        elif option == 'engines':
            return widget_info['var'].get()
        else:
            return self._get_string_value(widget_info, option)

    def _get_screen_capture_value(self, widget_info):
        dropdown_val = widget_info['dropdown_var'].get()
        text_val = widget_info['text_var'].get().strip()

        if dropdown_val == 'coordinates':
            return text_val
        elif dropdown_val == 'entire screen':
            try:
                screen = int(text_val)
            except ValueError:
                screen = 1
            if screen < 1:
                screen = 1
            return f'screen_{screen}'
        elif dropdown_val == 'window':
            return text_val
        else:
            return ''

    def _get_screen_capture_window_value(self, widget_info):
        dropdown_val = widget_info['dropdown_var'].get()
        text_val = widget_info['text_var'].get().strip()

        if dropdown_val == 'automatic selection':
            return ''
        elif dropdown_val == 'coordinates':
            return text_val
        else:
            return 'window'

    def _get_string_value(self, widget_info, option):
        value = widget_info['var'].get()

        if any(char in value for char in [' ', '\\', '\t']):
            return f'"{value}"'

        return value

    def save_config(self):
        try:
            config_dir = os.path.dirname(self.config_path)
            if not os.path.exists(config_dir):
                os.makedirs(config_dir)

            config = configparser.ConfigParser()
            config['general'] = {}

            for option in self.widgets:
                value = self._get_widget_value(option)
                config['general'][option] = value

            for section in self.config.sections():
                if section.lower() == 'general' or section.lower().startswith('pipeline.'):
                    continue
                config[section] = dict(self.config[section])

            for name, section_data in self.pipeline_sections_data.items():
                config[f'pipeline.{name}'] = {key: str(value) for key, value in section_data.items()}

            with open(self.config_path, 'w', encoding='utf-8') as f:
                config.write(f)

            self.status_var.set(f'Configuration saved to {self.config_path}')
            messagebox.showinfo('Success', 'Configuration saved successfully!')
        except Exception as e:
            messagebox.showerror('Error', f'Failed to save config: {str(e)}')

    def reset_to_defaults(self):
        self._set_all_defaults(update_ui=True)


def main():
    if not editor_available:
        print('tkinter is not installed, unable to open editor')
        sys.exit(1)

    global hotkey_recorder
    hotkey_recorder = HotkeyRecorder()
    hotkey_recorder.start_listener()

    if sys.platform == 'win32':
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    root = tk.Tk()
    app = ConfigGUI(root)
    root.mainloop()
    root.update()

    hotkey_recorder.stop_listener()
