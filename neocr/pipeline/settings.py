"""Pipeline-owned processing settings and documented model recommendations.

Required tensor transforms belong to model adapters. Optional image/text
processing is resolved once: recommendations < pipeline overrides < request.
Global and shared-model processing overrides are deliberately not consumed.
"""

import re
import unicodedata
from dataclasses import dataclass, field

from .base import Choice, Param


@dataclass(frozen=True)
class ProcessingOption:
    group: str
    label: str
    param: Param


def _option(name, group, label, default, help, choices=None, low=None, high=None):
    return name, ProcessingOption(group, label, Param(
        name, type(default), default, Choice(choices) if choices else None,
        low, high, help,
    ))


PROCESSING_OPTIONS = dict([
    _option('language', 'Models', 'Recognition language', 'ja',
            'Language for this pipeline. Recognition is limited by the selected recognizer, not the detector.'),
    _option('trim_margins', 'Image Preparation', 'Trim uniform margins', False,
            'Remove uniform outer scan margins before detection. Returned coordinates still refer to the original image.'),
    _option('trim_threshold', 'Image Preparation', 'Margin color tolerance', 12,
            'Maximum channel difference from the border color considered a margin (0-255). Higher values may remove faint content.', low=0, high=255),
    _option('deskew', 'Image Preparation', 'Deskew quadrilateral crops', True,
            'Rectify genuine four-corner detections, preserving vertical text. Does not undo crops the detector prepared. Region boxes are not treated as detected individual text lines.'),
    _option('mask_crops', 'Image Preparation', 'Mask surrounding artwork', False,
            'Hide the pixels around the text in recognition crops, using the text mask stage if there is one, else the masks of the detector. The surroundings become white, or black around light text. Probability masks use a 0.5 cutoff; integer masks use nonzero pixels. Off by default: imperfect masks may erase characters.'),
    _option('crop_padding_mode', 'Image Preparation', 'Crop margin policy', 'none',
            'None uses the detected extent. Contact adds a margin limited by nearby text; uniform adds it on every side. Crops the detector prepared are never padded again.',
            choices=['none', 'contact', 'uniform']),
    _option('crop_padding_ratio', 'Image Preparation', 'Extra crop margin', 0.0,
            'Margin as a fraction of the short side, only when a margin policy is enabled. Padding does not enlarge reported detection boxes.', low=0.0, high=1.0),
    _option('crop_padding_limit', 'Image Preparation', 'Largest extra margin', 0,
            'Upper limit of the extra margin in pixels, whatever the ratio gives; 0 sets no limit. Some readers were trained on boxes grown by a few pixels.', low=0, high=256),
    _option('text_orientation', 'Detection & Layout', 'Text direction', 'auto',
            'Auto preserves model direction evidence. A region containing several columns is not classified solely from its outer aspect ratio. Override only for uniformly oriented pages.',
            choices=['auto', 'vertical', 'horizontal']),
    _option('keep_unassigned_lines', 'Detection & Layout', 'Keep lines outside regions', True,
            'Keep credible text from the line detector even when the region detector missed its container; mark these lines unassigned.'),
    _option('region_shrink', 'Detection & Layout', 'Region assignment scale', 1.0,
            'Scale regions around their center for assignment only. Does not change the model geometry or shrink text crops; below 1 may separate adjacent containers.', low=0.5, high=1.5),
    _option('region_fallback', 'Detection & Layout', 'Read empty text regions', 'empty',
            'Empty: read a sufficiently confident text region only when no line detector covers it. Off disables recovery. Panels and balloons are never recognized.', choices=['empty', 'off']),
    _option('region_fallback_min_conf', 'Detection & Layout', 'Recovery confidence', 0.5,
            'Minimum region confidence for a whole-region recovery crop. Increase to reduce text hallucinated from artwork.', low=0.0, high=1.0),
    _option('region_fallback_coverage', 'Detection & Layout', 'Recovery coverage limit', 0.25,
            'Do not recover a region if the union of all detected text lines covers this fraction of its area. Coverage includes lines assigned to neighboring regions.', low=0.0, high=1.0),
    _option('region_fallback_overlap', 'Detection & Layout', 'Duplicate recovery overlap', 0.9,
            'Suppress recovery crops that cover essentially the same area. This is intersection over the smaller area, not IoU.', low=0.0, high=1.0),
    _option('region_contain_action', 'Detection & Layout', 'Nested text regions', 'merge',
            'Merge unions a text region lying mostly inside another into its container, whatever their scores (detectors often score the inner fragment higher). Drop removes fragments inside a higher-scored region. Keep returns the detector output unchanged. Panels, balloons and text never affect one another.',
            choices=['merge', 'drop', 'keep']),
    _option('region_contain_thresh', 'Detection & Layout', 'Nested region coverage', 0.8,
            'Fraction of a region that must lie inside another region of the same class to be merged or dropped. 0 disables nested-region handling.', low=0.0, high=1.0),
    _option('region_nms', 'Detection & Layout', 'IoU-suppress raw regions', False,
            'Run IoU non-maximum suppression on raw region candidates before nested-region handling. Only detectors returning raw candidates (the AnimeText ONNX backend) are affected; others always suppress internally. On the local ground truth it added nothing once nested regions are merged.'),
    _option('join_fragments', 'Detection & Layout', 'Join split line pieces', False,
            'Merge pieces of one detected line that the line detector split at a long dash, a wide space or a panel border: same direction, on one centre line, similar thickness. Neighbouring columns, ruby and separate balloons stacked in a column are offset sideways and stay separate.'),
    _option('fragment_gap', 'Detection & Layout', 'Largest joined gap', 2.0,
            'Largest gap between joined pieces, in line thicknesses. A date such as 1月22日 (金) needs about 2.', low=0.0, high=4.0),
    _option('group_lines', 'Detection & Layout', 'Group lines into blocks', False,
            'Cluster line-detector output into blocks by geometry (orientation, thickness, gaps, alignment), following the Chimahon line merger. Lines already grouped by the detector or a region stage keep their grouping.'),
    _option('split_regions', 'Detection & Layout', 'Split merged text regions', False,
            'Separate balloons that the region detector returned as one region, by the position, size and direction of their lines, and gather lines outside every region into blocks. Needs a region detector and a line detector.'),
    _option('split_gap', 'Detection & Layout', 'Largest gap within a block', 0.9,
            'With Split merged text regions: largest gap between neighbouring lines of one balloon, in thicknesses of the thinner line.', low=0.0, high=4.0),
    _option('recognition_unit', 'Detection & Layout', 'Recognition unit', 'line',
            'Line reads every detected line. Block reads each block of grouped lines as one crop, masked to the union of its lines, which suits text-box readers; the text is then aligned back onto the lines by character boxes (the recognizer\'s or an aligner\'s) or, failing that, by line length.',
            choices=['line', 'block']),
    _option('reorder_text', 'Detection & Layout', 'Order detected lines', False,
            'Order genuine text lines within their existing block. Region-only reads keep their grouping; this does not invent line boxes or cross panel boundaries.'),
    _option('merge_close_paragraphs', 'Detection & Layout', 'Merge neighboring blocks', False,
            'Advanced layout preference. Keep off for manga speech balloons and mixed headers/lists; distinct containers must remain distinct.'),
    _option('support_center_aligned_text', 'Detection & Layout', 'Centered text layout', False,
            'With Merge neighboring blocks enabled, also accept centered alignment. Never merge different known region containers or region-only reads.'),
    _option('deduplicate', 'Text Cleanup', 'Remove confirmed duplicates', True,
            'Remove only near-identical ordered text with near-identical geometry. Shared characters, repeated dialogue in other places, or longer text alone are not sufficient.'),
    _option('min_line_confidence', 'Text Cleanup', 'Minimum recognition confidence', 0.0,
            'Hide lines read with a lower recognizer confidence; lines without a confidence are kept. Recognizer scales differ, so 0 (off) unless the recognizer recommends a value. PaddleOCR drops reads under 0.5 by default: most are artwork read as text.', low=0.0, high=1.0),
    _option('furigana_filter', 'Text Cleanup', 'Hide confirmed ruby text', False,
            'Use kana content, relative glyph thickness, direction, and a nearby larger parent line. Short dialogue is not ruby by length alone. Unavailable for block-only recognition.'),
    _option('normalization_nfkc', 'Text Cleanup', 'Unicode compatibility normalization', False,
            'Apply NFKC (for example full-width Latin characters become standard-width). Raw model text remains available separately.'),
    _option('normalization_strip_control', 'Text Cleanup', 'Normalize control whitespace', False,
            'Replace carriage returns, tabs, and line breaks inside recognized text with a space; explicit OCR line geometry is preserved.'),
    _option('normalization_cjk_spaces', 'Text Cleanup', 'Remove spaces between CJK characters', False,
            'Remove spaces only between adjacent Japanese, Chinese, or Korean characters, preserving spaces between Latin words. Recommended by Hayai.'),
    _option('normalization_h2z', 'Text Cleanup', 'Convert Latin text to full width', False,
            'Convert ASCII letters/digits and half-width kana to full width. This conflicts with NFKC; choose only one width policy.'),
    _option('regex_filter', 'Text Cleanup', 'Text removal expression', '',
            'Optional regular expression removed from recognized text. Destructive: leave empty unless you know which text to exclude.'),
    _option('output_format', 'Output', 'Output format', 'json',
            'JSON includes text, original-image geometry, all layout classes and compact masks. Text exports only the formatted transcription.', choices=['json', 'text']),
    _option('layout_masks', 'Output', 'Include masks in JSON', True,
            'Pixel masks of the detected regions and of the page text. They are most of the size of a result (several MB per page); turn them off when only text and boxes are needed.'),
    _option('join_lines', 'Output', 'Join lines without separators', False,
            'Affects plain-text formatting, not the line geometry in JSON.'),
    _option('join_paragraphs', 'Output', 'Join blocks without separators', False,
            'Affects plain-text formatting; distinct region boxes are retained.'),
    _option('line_separator', 'Output', 'Line separator', r'\n',
            'Separator between OCR lines in text output. Use \\n for a newline; ignored when Join lines is enabled.'),
    _option('paragraph_separator', 'Output', 'Block separator', r'\n\n',
            'Separator between blocks in text output. Does not alter the text stored on individual JSON lines.'),
])

LAYERABLE_DEFAULTS = {key: opt.param.default for key, opt in PROCESSING_OPTIONS.items()}
GLOBAL_ONLY_KEYS = {
    'read_from', 'read_from_secondary', 'write_to', 'delay_seconds', 'websocket_port',
    'notifications', 'tray_icon', 'show_log_at_startup', 'pause_at_startup', 'auto_pause',
    'delete_images', 'skip_existing_images', 'verbosity', 'engines', 'preload',
    'engine_secondary', 'pipeline_cache_max', 'backend_preference', 'uwu',
}
NORMALIZATION_PRESETS = {
    'none': [],
    'hayai_official': ['normalization_nfkc', 'normalization_strip_control', 'normalization_cjk_spaces'],
}
# comictxt spellings, accepted wherever a processing key is (`--set region.nms=true`).
SETTING_ALIASES = {'region.contain_thresh': 'region_contain_thresh',
                   'region.contain_action': 'region_contain_action',
                   'region.nms': 'region_nms'}


def canonical_setting(key):
    return SETTING_ALIASES.get(key, key)


@dataclass
class Settings:
    values: dict = field(default_factory=lambda: dict(LAYERABLE_DEFAULTS))
    sources: dict = field(default_factory=dict)

    def __getattr__(self, name):
        if name in LAYERABLE_DEFAULTS:
            return self.values.get(name, LAYERABLE_DEFAULTS[name])
        raise AttributeError(name)

    def get(self, name, default=None):
        return self.values.get(name, LAYERABLE_DEFAULTS.get(name, default))


def expand_preset(layer):
    result = {canonical_setting(key): value for key, value in (layer or {}).items()}
    if 'normalization' in result:
        preset = result.pop('normalization')
        if preset not in NORMALIZATION_PRESETS:
            raise ValueError(f'Unknown normalization preset: {preset}')
        flags = NORMALIZATION_PRESETS[preset]
        for name in ('normalization_nfkc', 'normalization_strip_control', 'normalization_cjk_spaces', 'normalization_h2z'):
            result.setdefault(name, name in flags)
    return result


def validate_processing(layer):
    clean = {}
    for key, value in expand_preset(layer).items():
        if key not in PROCESSING_OPTIONS:
            raise ValueError(f'{key!r} is not a pipeline processing setting')
        param = PROCESSING_OPTIONS[key].param
        clean[key] = param.validate(value)
    if clean.get('regex_filter'):
        try:
            re.compile(clean['regex_filter'])
        except re.error as error:
            raise ValueError(f'Invalid text removal expression: {error}') from error
    if clean.get('normalization_nfkc') and clean.get('normalization_h2z'):
        raise ValueError('Choose NFKC or full-width conversion, not both')
    return clean


def recommended_processing(detector=None, recognizer=None, unified=None, region_detector=None, language=None,
                           aligner=None, masker=None):
    values = dict(LAYERABLE_DEFAULTS)
    for engine in (region_detector, detector, recognizer, unified):
        values.update(getattr(engine, 'RECOMMENDED_PROCESSING', {}) or {})
    if language is not None:
        values['language'] = language
    if detector is not None and getattr(detector, 'detection_granularity', 'line') == 'line':
        values['reorder_text'] = True
        # A reader that leaves ruby out of its text (furigana_filter False) needs no second filter:
        # the geometric one also takes short kana columns of dialogue for ruby.
        reader = getattr(recognizer, 'RECOMMENDED_PROCESSING', {}) or {}
        values['furigana_filter'] = values['language'] == 'ja' and reader.get('furigana_filter', True)
        values['split_regions'] = region_detector is not None
        # Detectors without their own blocks: one paragraph per balloon instead of per line.
        capabilities = getattr(detector, 'capabilities', None)
        values['group_lines'] = not (capabilities and capabilities.paragraphs)
    return values


def merge_settings(global_layer=None, model_layers=None, pipeline_layer=None,
                   request_layer=None, pipeline_name='', recommendations=None):
    # The first two arguments are retained for callers from 2.x, but global
    # processing is no longer an input. Config migration removes those keys.
    values = dict(LAYERABLE_DEFAULTS)
    values.update(recommendations or {})
    sources = {key: 'recommended' for key in values}
    for layer, source in ((pipeline_layer, 'pipeline'), (request_layer, 'request')):
        overrides = validate_processing(layer)
        values.update(overrides)
        sources.update({key: source for key in overrides})
    if values['normalization_nfkc'] and values['normalization_h2z']:
        raise ValueError('Choose NFKC or full-width conversion, not both')
    return Settings(values, sources)


def model_settings_layer(engine, config):
    """Processing is configured on pipelines, never shared model sections."""
    return {}


def normalize_text(text, settings):
    if settings.normalization_strip_control:
        text = re.sub(r'[\r\n\t]+', ' ', text)
    if settings.normalization_nfkc:
        text = unicodedata.normalize('NFKC', text)
    if settings.normalization_h2z:
        import jaconv
        text = jaconv.h2z(text, ascii=True, digit=True)
    if settings.normalization_cjk_spaces:
        cjk = r'[\u4e00-\u9fff\u3040-\u30ff\u3400-\u4dbf\uac00-\ud7af]'
        text = re.sub(f'(?<={cjk})\\s+(?={cjk})', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
    if settings.regex_filter:
        text = re.sub(settings.regex_filter, '', text)
    return text
