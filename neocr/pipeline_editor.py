"""Pipeline configuration dialog: grouped, recommended, and explicit values."""

import tkinter as tk
from tkinter import messagebox, ttk

from .engines.registry import AVAILABLE_DETECTORS, AVAILABLE_MASKERS, AVAILABLE_RECOGNIZERS, AVAILABLE_UNIFIED
from .pipeline.base import Param, params_schema, parameter_defaults
from .pipeline.settings import (
    PROCESSING_OPTIONS, canonical_setting, expand_preset, recommended_processing, validate_processing,
)
from .pipeline_manager import _ROLES, PipelineDescriptor
from .ui_helpers import Tooltip, scrollable_page


class PipelineDialog:
    def __init__(self, editor, name=None, descriptor=None):
        self.editor = editor
        self.edit_name = name
        self.section = dict(editor.pipeline_sections_data.get(name, {}))
        if descriptor and not self.section:
            self.section.update({role: getattr(descriptor, role) for role in _ROLES if getattr(descriptor, role)})
        self.custom = expand_preset({key: value for key, value in self.section.items()
                                     if canonical_setting(key) in PROCESSING_OPTIONS or key == 'normalization'})
        self.parameters = {key: value for key, value in self.section.items()
                           if '.' in key and canonical_setting(key) not in PROCESSING_OPTIONS}
        self.refreshing = False
        self.window = tk.Toplevel(editor.root)
        self.window.title('Edit Pipeline' if name else 'Add Pipeline')
        self.window.transient(editor.root)
        self.window.geometry(f'{min(970, self.window.winfo_screenwidth()-60)}x{min(790, self.window.winfo_screenheight()-80)}')
        top = ttk.Frame(self.window, padding=10)
        top.pack(fill=tk.X)
        ttk.Label(top, text='Pipeline name').grid(row=0, column=0, sticky='w')
        self.name_var = tk.StringVar(value=name or (descriptor.name.replace('+', '_') if descriptor else ''))
        entry = ttk.Entry(top, textvariable=self.name_var, state='readonly' if name else 'normal')
        entry.grid(row=0, column=1, sticky='ew', padx=8)
        Tooltip(entry, 'Unique lowercase name used by the tray, CLI, preload list and clients.')
        self.preload = tk.BooleanVar(value=editor._as_bool(self.section.get('preload', False)))
        preload = ttk.Checkbutton(top, text='Preload at startup', variable=self.preload)
        preload.grid(row=0, column=2, sticky='w')
        Tooltip(preload, 'Load models at launch unless an explicit preload list overrides the flags. Otherwise load on first request.')
        self.roles = {}
        self.role_widgets = {}
        for row, (role, label, table) in enumerate((
                ('unified', 'Single-pass engine', AVAILABLE_UNIFIED),
                ('region_detector', 'Optional region/layout detector', AVAILABLE_DETECTORS),
                ('detector', 'Text detector', AVAILABLE_DETECTORS),
                ('recognizer', 'Text recognizer', AVAILABLE_RECOGNIZERS),
                ('aligner', 'Optional block aligner', {name: cls for name, cls in AVAILABLE_RECOGNIZERS.items()
                                                      if cls.capabilities.symbol_bounding_boxes}),
                ('masker', 'Optional text mask', AVAILABLE_MASKERS)), 1):
            ttk.Label(top, text=label).grid(row=row, column=0, sticky='w')
            var = tk.StringVar(value=self.section.get(role, ''))
            widget = ttk.Combobox(top, textvariable=var, values=['']+sorted(table), state='readonly')
            widget.grid(row=row, column=1, columnspan=2, sticky='ew', padx=8, pady=2)
            Tooltip(widget, 'Choose a model; recommendations and supported processing update below. A single-pass engine replaces all other stages.'
                    if role == 'unified' else 'With block recognition, a character-box reader places the recognizer\'s block text on the detected lines. Unused when the recognizer returns character boxes itself.'
                    if role == 'aligner' else 'Adds a pixel mask of the lettering to the JSON layout, for cleaning or typesetting. With Mask surrounding artwork it also hides everything else from the recognizer.'
                    if role == 'masker' else 'Choose a composable model. A region detector groups text; only text classes are recognized. Non-text layout is retained in JSON.')
            self.roles[role] = var
            self.role_widgets[role] = widget
            var.trace_add('write', lambda *_, selected=role: self.refresh(selected))
        top.columnconfigure(1, weight=1)

        self.notebook = ttk.Notebook(self.window)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10)
        groups = ['Models', 'Image Preparation', 'Detection & Layout', 'Text Cleanup', 'Output']
        self.pages = {group: scrollable_page(self.notebook, group) for group in groups}
        self.fields = {}
        for key, option in PROCESSING_OPTIONS.items():
            parent = self.pages[option.group]
            frame = ttk.Frame(parent, padding=(0, 4))
            frame.pack(fill=tk.X)
            label = ttk.Label(frame, text=option.label, width=31)
            label.pack(side=tk.LEFT)
            custom = tk.BooleanVar(value=key in self.custom)
            use_custom = ttk.Checkbutton(frame, text='Customize', variable=custom,
                                         command=lambda k=key: self.toggle_custom(k))
            use_custom.pack(side=tk.RIGHT)
            variable, widget = self.field(frame, option.param, self.custom.get(key, option.param.default))
            widget.pack(side=tk.LEFT, fill=tk.X, expand=True)
            status = ttk.Label(frame, text='', width=17)
            status.pack(side=tk.RIGHT)
            self.fields[key] = (variable, widget, custom, status)
            for target in (label, widget, use_custom, status):
                Tooltip(target, lambda k=key: self.processing_help(k))
            variable.trace_add('write', lambda *_, k=key: self.record_custom(k))
        self.model_frame = ttk.Frame(self.pages['Models'])
        self.model_frame.pack(fill=tk.BOTH, expand=True, pady=8)
        footer = ttk.Frame(self.window, padding=10)
        footer.pack(fill=tk.X)
        self.restore = ttk.Button(footer, text='Restore Processing Recommendations', command=self.reset_processing)
        self.restore.pack(side=tk.LEFT)
        Tooltip(self.restore, 'Remove pipeline processing overrides only. Selected models, credentials, paths and runtime choices are preserved.')
        self.save_button = ttk.Button(footer, text='Save Pipeline', command=self.save)
        self.save_button.pack(side=tk.RIGHT)
        Tooltip(self.save_button, 'Validate this pipeline and update the editor. The main Save button writes a backed-up configuration to disk.')
        close = ttk.Button(footer, text='Cancel', command=self.window.destroy)
        close.pack(side=tk.RIGHT, padx=6)
        Tooltip(close, 'Discard changes in this dialog.')
        self.refresh()

    @staticmethod
    def field(parent, param, value):
        if param.type is bool:
            variable = tk.BooleanVar(value=str(value).lower() in ('true', '1', 'yes'))
            widget = ttk.Checkbutton(parent, variable=variable)
        else:
            variable = tk.StringVar(value='' if value is None else str(value))
            if param.choices:
                widget = ttk.Combobox(parent, textvariable=variable, values=param.choices.values, state='readonly')
            elif param.type in (int, float):
                widget = ttk.Spinbox(parent, textvariable=variable, from_=param.min if param.min is not None else -1000000,
                                     to=param.max if param.max is not None else 1000000,
                                     increment=1 if param.type is int else .05, width=12)
            else:
                widget = ttk.Entry(parent, textvariable=variable,
                                   show='*' if param.name in ('api_key', 'password', 'token', 'secret') else '')
        return variable, widget

    def descriptor(self):
        return PipelineDescriptor(self.name_var.get(), **{role: var.get() or None for role, var in self.roles.items()})

    def processing_help(self, key):
        option = PROCESSING_OPTIONS[key]
        value = self.recommended.get(key, option.param.default)
        extra = '' if self.supported(key) else '\nUnavailable for this composition: requires genuine line geometry, masks, or a region stage.'
        return f'{option.param.help}\nRecommended: {value!r}. Explicit custom values override recommendations.{extra}'

    def supported(self, key):
        detector = self.classes.get('detector')
        if key in ('furigana_filter', 'reorder_text', 'merge_close_paragraphs', 'support_center_aligned_text'):
            provider = self.classes.get('unified') or detector
            return bool(provider and provider.capabilities.line_bounding_boxes)
        if key in ('group_lines', 'recognition_unit', 'join_fragments', 'fragment_gap'):
            return bool(detector and detector.capabilities.line_bounding_boxes)
        if key in ('deskew', 'crop_padding_mode', 'crop_padding_ratio', 'crop_padding_limit'):
            return bool(detector)
        if key in ('region_contain_action', 'region_contain_thresh', 'region_nms'):
            return bool(self.classes.get('region_detector')
                        or getattr(detector, 'detection_granularity', 'line') == 'region')
        if key in ('split_regions', 'split_gap'):
            return bool(self.classes.get('region_detector') and detector and detector.capabilities.line_bounding_boxes)
        if key.startswith('region_') or key == 'keep_unassigned_lines':
            return bool(self.classes.get('region_detector'))
        if key == 'mask_crops':
            return bool(self.classes.get('masker') or detector and detector.capabilities.masks)
        return True

    def record_custom(self, key):
        if not self.refreshing and self.fields[key][2].get():
            self.custom[key] = self.fields[key][0].get()
            if key == 'language':
                self.window.after_idle(self.refresh)

    def toggle_custom(self, key):
        variable, _, custom, _ = self.fields[key]
        if custom.get():
            self.custom[key] = variable.get()
        else:
            self.custom.pop(key, None)
        self.refresh()

    def reset_processing(self):
        self.custom.clear()
        self.refresh()

    def refresh(self, changed=None):
        if self.refreshing:
            return
        self.refreshing = True
        try:
            if changed == 'unified' and self.roles['unified'].get():
                for role in _ROLES[:-1]:
                    self.roles[role].set('')
            elif changed in _ROLES[:-1] and self.roles[changed].get():
                self.roles['unified'].set('')
            try:
                self.classes = self.descriptor().engine_classes()
            except ValueError:
                self.classes = {}
            unified = bool(self.roles['unified'].get())
            for role, widget in self.role_widgets.items():
                if role != 'unified':
                    widget.state(['disabled'] if unified else ['!disabled'])
            self.recommended = recommended_processing(**self.classes, language=self.custom.get('language'))
            for key, (variable, widget, custom, status) in self.fields.items():
                custom.set(key in self.custom)
                variable.set(self.custom.get(key, self.recommended[key]))
                enabled = key in self.custom and self.supported(key)
                widget.state(['!disabled'] if enabled else ['disabled'])
                status.configure(text='Customized' if key in self.custom else 'Recommended')
            if changed or not self.model_frame.winfo_children():
                self.build_model_fields()
        finally:
            self.refreshing = False

    def build_model_fields(self):
        for widget in self.model_frame.winfo_children():
            widget.destroy()
        self.parameter_fields = {}
        for role, cls in self.classes.items():
            group = ttk.LabelFrame(self.model_frame, text=f'{role.replace("_", " ").title()}: {cls.readable_name}', padding=6)
            group.pack(fill=tk.X, pady=6)
            schema = params_schema(cls)
            section = cls.config_entry or cls.name
            base = self.editor._read_config_section(section)
            local = {key[len(role)+1:]: value for key, value in self.parameters.items() if key.startswith(role+'.')}
            for key in local.keys() - {param.name for param in schema}:
                if key in ('repo_id', 'url', 'revision', 'filename', 'model_path', 'offline'):
                    schema.append(Param(key, bool if key == 'offline' else str,
                                        help='Explicit model-source override for this pipeline. Offline prevents downloads even when globally allowed.'))
            variant = self.editor.pipeline_manager._selected_variant(cls, {**base, **local})
            if variant:
                base.update(self.editor._read_config_section(f'{section}.{variant}'))
            defaults = parameter_defaults(cls, {**base, **local})
            for row, param in enumerate(schema):
                defaults.setdefault(param.name, param.default)
                key = f'{role}.{param.name}'
                label = ttk.Label(group, text=param.name.replace('_', ' ').capitalize())
                label.grid(row=row, column=0, sticky='w', padx=(0, 8), pady=2)
                value = local.get(param.name, base.get(param.name, defaults[param.name]))
                if isinstance(value, str):
                    value = self.editor._strip_quotes(value)
                invalid = None
                try:
                    value = param.validate(value) if value not in (None, '') else defaults[param.name]
                except ValueError as error:
                    invalid = str(error)
                variable, widget = self.field(group, param, value)
                widget.grid(row=row, column=1, sticky='ew')
                source = ttk.Label(group, text='Invalid value' if invalid else 'Pipeline override' if key in self.parameters else
                                     'Shared override' if param.name in base else 'Recommended')
                source.grid(row=row, column=2, padx=8)
                help_text = f'{param.help}\nRecommended for this variant: {defaults[param.name]!r}. Changes here apply only to this pipeline.'
                if invalid:
                    help_text += '\n' + invalid
                for target in (label, widget, source):
                    Tooltip(target, help_text)
                self.parameter_fields[key] = (param, variable)
                variable.trace_add('write', lambda *_, k=key, v=variable, label=source: self.parameter_changed(k, v, label))
            group.columnconfigure(1, weight=1)

    def parameter_changed(self, key, variable, label):
        if not self.refreshing:
            self.parameters[key] = variable.get()
            label.configure(text='Pipeline override')
            if key.rsplit('.', 1)[-1] in ('size', 'variant', 'backend', 'precision'):
                self.window.after_idle(self.build_model_fields)

    def save(self):
        name = self.name_var.get().strip().lower()
        try:
            if name != self.edit_name and name in self.editor.pipeline_sections_data:
                raise ValueError('That pipeline name already exists')
            section = {role: var.get() for role, var in self.roles.items() if var.get()}
            section['preload'] = 'true' if self.preload.get() else 'false'
            section.update(validate_processing(self.custom))
            for key, value in self.parameters.items():
                if key not in self.parameter_fields:
                    continue
                param = self.parameter_fields[key][0]
                section[key] = param.validate(value) if value != '' else param.default
            descriptor = self.editor.pipeline_manager.parse_section(name, section)
            if descriptor is None:
                raise ValueError('Choose a recognizer or a single-pass engine; region stages also require a line detector')
            descriptor.describe()  # Validate final effective recommendations/overrides too.
        except (ValueError, TypeError) as error:
            messagebox.showerror('Invalid pipeline', str(error), parent=self.window)
            return
        self.editor.pipeline_sections_data[name] = {key: value for key, value in section.items() if value is not None}
        self.editor._refresh_pipeline_list()
        self.editor.pipeline_tree.selection_set(name)
        self.editor.pipeline_tree.see(name)
        self.editor._update_pipeline_panels()
        self.window.destroy()
