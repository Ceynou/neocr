import collections
import re
import time

from PIL import Image
from loguru import logger

from ..config import config
from ..pipeline.data_types import BoundingBox, Line, OcrResult, Paragraph


class TextFiltering:
    def __init__(self, settings=None):
        from ..pipeline.settings import Settings
        settings = settings or Settings()
        self.language = settings.language
        self.json_output = settings.output_format == 'json'
        self.frame_stabilization = 0 if config.get_general('screen_capture_delay_seconds') == -1 else config.get_general('screen_capture_frame_stabilization')
        self.line_recovery = not self.json_output and config.get_general('screen_capture_line_recovery')
        self.furigana_filter = settings.furigana_filter
        self.merge_close_paragraphs = settings.merge_close_paragraphs
        self.support_center_aligned_text = settings.support_center_aligned_text
        self.debug_filtering = config.get_general('uwu')
        self.last_frame_data = (None, None)
        self.last_last_frame_data = (None, None)
        self.stable_frame_data = None
        self.last_frame_text = []
        self.last_last_frame_text = []
        self.stable_frame_text = []
        self.processed_stable_frame = False
        self.frame_stabilization_timestamp = 0
        self.cj_regex = re.compile(r'[\u3041-\u3096\u30A1-\u30FA\u4E01-\u9FFF]')
        self.kanji_regex = re.compile(r'[\u4E00-\u9FFF]')
        self.regex = self._get_regex()
        self.manual_regex_filter = self._get_manual_regex_filter()
        self.kana_variants = {
            'ぁ': ['ぁ', 'あ'], 'あ': ['ぁ', 'あ'],
            'ぃ': ['ぃ', 'い'], 'い': ['ぃ', 'い'],
            'ぅ': ['ぅ', 'う'], 'う': ['ぅ', 'う'],
            'ぇ': ['ぇ', 'え'], 'え': ['ぇ', 'え'],
            'ぉ': ['ぉ', 'お'], 'お': ['ぉ', 'お'],
            'ァ': ['ァ', 'ア'], 'ア': ['ァ', 'ア'],
            'ィ': ['ィ', 'イ'], 'イ': ['ィ', 'イ'],
            'ゥ': ['ゥ', 'ウ'], 'ウ': ['ゥ', 'ウ'],
            'ェ': ['ェ', 'エ'], 'エ': ['ェ', 'エ'],
            'ォ': ['ォ', 'オ'], 'オ': ['ォ', 'オ'],
            'ゃ': ['ゃ', 'や'], 'や': ['ゃ', 'や'],
            'ゅ': ['ゅ', 'ゆ'], 'ゆ': ['ゅ', 'ゆ'],
            'ょ': ['ょ', 'よ'], 'よ': ['ょ', 'よ'],
            'ャ': ['ャ', 'ヤ'], 'ヤ': ['ャ', 'ヤ'],
            'ュ': ['ュ', 'ユ'], 'ユ': ['ュ', 'ユ'],
            'ョ': ['ョ', 'ヨ'], 'ヨ': ['ョ', 'ヨ'],
            'っ': ['っ', 'つ'], 'つ': ['っ', 'つ'],
            'ッ': ['ッ', 'ツ'], 'ツ': ['ッ', 'ツ'],
            'ゎ': ['ゎ', 'わ'], 'わ': ['ゎ', 'わ'],
            'ヮ': ['ヮ', 'ワ'], 'ワ': ['ヮ', 'ワ']
        }

    def _get_regex(self):
        if self.language == 'ja':
            return self.cj_regex
        elif self.language == 'zh':
            return self.kanji_regex
        elif self.language == 'ko':
            return re.compile(r'[\uAC00-\uD7AF]')
        elif self.language == 'ar':
            return re.compile(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]')
        elif self.language == 'ru':
            return re.compile(r'[\u0400-\u04FF\u0500-\u052F\u2DE0-\u2DFF\uA640-\uA69F\u1C80-\u1C8F]')
        elif self.language == 'el':
            return re.compile(r'[\u0370-\u03FF\u1F00-\u1FFF]')
        elif self.language == 'he':
            return re.compile(r'[\u0590-\u05FF\uFB1D-\uFB4F]')
        elif self.language == 'th':
            return re.compile(r'[\u0E00-\u0E7F]')
        else:
            # Latin Extended regex for many European languages/English
            return re.compile(
            r'[a-zA-Z\u00C0-\u00FF\u0100-\u017F\u0180-\u024F\u0250-\u02AF\u1D00-\u1D7F\u1D80-\u1DBF\u1E00-\u1EFF\u2C60-\u2C7F\uA720-\uA7FF\uAB30-\uAB6F]')

    def _get_manual_regex_filter(self):
        manual_regex_filter = config.get_general('screen_capture_regex_filter')
        if manual_regex_filter:
            try:
                return re.compile(manual_regex_filter)
            except re.error as e:
                logger.warning(f'Invalid screen capture regex filter: {e}')
        return None

    def _convert_small_kana_to_big(self, text):
        converted_text = ''.join(self.kana_variants.get(char, [char])[-1] for char in text)
        return converted_text

    def get_line_text(self, line):
        if line.text is not None:
            return line.text
        text_parts = []
        for i, w in enumerate(line.words):
            text_parts.append(w.text)
            if i < len(line.words) - 1:
                if w.separator is not None:
                    text_parts.append(w.separator)
                else:
                    text_parts.append(' ')
        return ''.join(text_parts)

    def _normalize_line_for_comparison(self, line_text):
        if not line_text.strip().replace('\n', ''):
            return ''
        filtered_text = ''.join(self.regex.findall(line_text))
        if self.language == 'ja':
            filtered_text = self._convert_small_kana_to_big(filtered_text)
        return filtered_text

    def find_changed_lines(self, pil_image, current_result):
        if self.frame_stabilization == 0:
            changed_lines = self._find_changed_lines_impl(current_result, self.last_frame_data[1])
            if changed_lines is None:
                return 0, 0, None
            changed_lines_count = len(changed_lines)
            self.last_frame_data = (pil_image, current_result)
            if changed_lines_count and not self.json_output:
                changed_regions_image = self._create_changed_regions_image(pil_image, changed_lines, None, None)
                if not changed_regions_image:
                    logger.warning('Error occurred while creating the differential image')
                    return 0, 0, None
                return changed_lines_count, 0, changed_regions_image
            else:
                return changed_lines_count, 0, None

        changed_lines_stabilization = self._find_changed_lines_impl(current_result, self.last_frame_data[1])
        if changed_lines_stabilization is None:
            return 0, 0, None

        frames_match = len(changed_lines_stabilization) == 0

        logger.debug(f"Frames match: '{frames_match}'")

        if frames_match:
            if self.processed_stable_frame:
                return 0, 0, None
            if time.monotonic() - self.frame_stabilization_timestamp < self.frame_stabilization:
                return 0, 0, None
            changed_lines = self._find_changed_lines_impl(current_result, self.stable_frame_data)
            if self.line_recovery and self.last_last_frame_data:
                logger.debug('Checking for missed lines')
                recovered_lines = self._find_changed_lines_impl(self.last_last_frame_data[1], self.stable_frame_data, current_result)
                recovered_lines_count = len(recovered_lines) if recovered_lines else 0
            else:
                recovered_lines_count = 0
                recovered_lines = []
            self.processed_stable_frame = True
            self.stable_frame_data = current_result
            changed_lines_count = len(changed_lines)
            if (changed_lines_count or recovered_lines_count) and not self.json_output:
                if recovered_lines:
                    changed_regions_image = self._create_changed_regions_image(pil_image, changed_lines, self.last_last_frame_data[0], recovered_lines)
                else:
                    changed_regions_image = self._create_changed_regions_image(pil_image, changed_lines, None, None)

                if not changed_regions_image:
                    logger.warning('Error occurred while creating the differential image')
                    return 0, 0, None
                return changed_lines_count, recovered_lines_count, changed_regions_image
            else:
                return changed_lines_count, recovered_lines_count, None
        else:
            self.last_last_frame_data = self.last_frame_data
            self.last_frame_data = (pil_image, current_result)
            self.processed_stable_frame = False
            self.frame_stabilization_timestamp = time.monotonic()
            return 0, 0, None

    def _find_changed_lines_impl(self, current_result, previous_result, next_result=None):
        if not current_result:
            return None

        changed_lines = []
        current_lines = []
        previous_lines = []
        current_text = []
        previous_text = []

        for p in current_result.paragraphs:
            current_lines.extend(p.lines)
        if len(current_lines) == 0:
            return None

        for current_line in current_lines:
            current_text_line = self.get_line_text(current_line)
            current_text_line = self._normalize_line_for_comparison(current_text_line)
            current_text.append(current_text_line)
        if all(not current_text_line for current_text_line in current_lines):
            return None

        if previous_result:
            for p in previous_result.paragraphs:
                previous_lines.extend(p.lines)
            if next_result:
                for p in next_result.paragraphs:
                    previous_lines.extend(p.lines)

            for previous_line in previous_lines:
                previous_text_line = self.get_line_text(previous_line)
                previous_text_line = self._normalize_line_for_comparison(previous_text_line)
                previous_text.append(previous_text_line)

        all_previous_text = ''.join(previous_text)

        logger.debug("Previous text: '{}'", previous_text)

        for i, current_text_line in enumerate(current_text):
            if not current_text_line:
                continue

            if not next_result and len(current_text_line) < 3:
                text_similar = current_text_line in previous_text
            else:
                text_similar = current_text_line in all_previous_text

            logger.debug("Current line: '{}' Similar: '{}'", current_text_line, text_similar)

            if not text_similar:
                if next_result:
                    logger.opt(colors=True).debug("<red>Recovered line: '{}'</>", current_text_line)
                changed_lines.append(current_lines[i])

        return changed_lines

    def find_changed_lines_text(self, current_result, two_pass_processing_active, recovered_lines_count):
        frame_stabilization_active = self.frame_stabilization != 0

        if (not frame_stabilization_active) or two_pass_processing_active:
            changed_lines, changed_lines_count = self._find_changed_lines_text_impl(current_result, self.last_frame_text, None, None, recovered_lines_count, True)
            if changed_lines is None:
                return [], 0
            self.last_frame_text = current_result
            return changed_lines, changed_lines_count

        changed_lines_stabilization, changed_lines_stabilization_count = self._find_changed_lines_text_impl(current_result, self.last_frame_text, None, None, 0, False)
        if changed_lines_stabilization is None:
            return [], 0

        frames_match = changed_lines_stabilization_count == 0

        logger.debug(f"Frames match: '{frames_match}'")

        if frames_match:
            if self.processed_stable_frame:
                return [], 0
            if time.monotonic() - self.frame_stabilization_timestamp < self.frame_stabilization:
                return [], 0
            if self.line_recovery and self.last_last_frame_text:
                logger.debug('Checking for missed lines')
                recovered_lines, recovered_lines_count = self._find_changed_lines_text_impl(self.last_last_frame_text, self.stable_frame_text, current_result, None, 0, False)
            else:
                recovered_lines_count = 0
                recovered_lines = []
            changed_lines, changed_lines_count = self._find_changed_lines_text_impl(current_result, self.stable_frame_text, None, recovered_lines, recovered_lines_count, True)
            self.processed_stable_frame = True
            self.stable_frame_text = current_result
            return changed_lines, changed_lines_count
        else:
            self.last_last_frame_text = self.last_frame_text
            self.last_frame_text = current_result
            self.processed_stable_frame = False
            self.frame_stabilization_timestamp = time.monotonic()
            return [], 0

    def _find_changed_lines_text_impl(self, current_result, previous_result, next_result, recovered_lines, recovered_lines_count, regex_filter):
        if recovered_lines:
            current_result = recovered_lines + current_result

        if len(current_result) == 0:
            return None, 0

        changed_lines = []
        current_lines = []
        previous_text = []

        for current_line in current_result:
            current_text_line = self._normalize_line_for_comparison(current_line)
            current_lines.append(current_text_line)
        if all(not current_text_line for current_text_line in current_lines):
            return None, 0

        for prev_line in previous_result:
            prev_text = self._normalize_line_for_comparison(prev_line)
            previous_text.append(prev_text)
        if next_result is not None:
            for next_text in next_result:
                previous_text.extend(next_text)

        all_previous_text = ''.join(previous_text)

        logger.opt(colors=True).debug("<magenta>Previous text: '{}'</>", previous_text)

        first = True
        changed_lines_count = 0
        len_recovered_lines = 0 if not recovered_lines else len(recovered_lines)
        for i, current_text in enumerate(current_lines):
            changed_line = current_result[i]

            if changed_line == '\n':
                changed_lines.append(changed_line)
                continue
            if not current_text:
                continue

            if next_result is not None and len(current_text) < 3:
                text_similar = current_text in previous_text
            else:
                text_similar = current_text in all_previous_text

            logger.opt(colors=True).debug("<magenta>Current line: '{}' Similar: '{}'</>", changed_line, text_similar)

            if text_similar:
                continue

            if (recovered_lines is None or i - len_recovered_lines < 0) and recovered_lines_count > 0:
                if any(line.startswith(current_text) for j, line in enumerate(current_lines) if i != j):
                    logger.opt(colors=True).debug("<magenta>Skipping recovered line: '{}'</>", changed_line)
                    recovered_lines_count -= 1
                    continue

            if next_result is not None:
                logger.opt(colors=True).debug("<red>Recovered line: '{}'</>", changed_line)

            if first and len(current_text) > 3:
                first = False
                # For the first line, check if it contains the end of previous text
                if regex_filter and all_previous_text:
                    overlap = self._find_overlap(all_previous_text, current_text)
                    if overlap and len(current_text) > len(overlap):
                        logger.opt(colors=True).debug("<magenta>Found overlap: '{}'</>", overlap)
                        changed_line = self._cut_at_overlap(changed_line, overlap)
                        logger.opt(colors=True).debug("<magenta>After cutting: '{}'</>", changed_line)

            if regex_filter and self.manual_regex_filter:
                changed_line = self.manual_regex_filter.sub('', changed_line)
            changed_lines.append(changed_line)
            changed_lines_count += 1

        return changed_lines, changed_lines_count

    def _find_overlap(self, previous_text, current_text):
        min_overlap_length = 3
        max_overlap_length = min(len(previous_text), len(current_text))

        for overlap_length in range(max_overlap_length, min_overlap_length - 1, -1):
            previous_end = previous_text[-overlap_length:]
            current_start = current_text[:overlap_length]

            if previous_end == current_start:
                return previous_end

        return None

    def _cut_at_overlap(self, current_line, overlap):
        pattern_parts = []
        for char in overlap:
            if char in self.kana_variants:
                variants = self.kana_variants[char]
                pattern_parts.append(f'[{"".join(variants)}]')
            else:
                pattern_parts.append(re.escape(char))

        overlap_pattern = r'.*?'.join(pattern_parts)
        full_pattern = r'^.*?' + overlap_pattern

        logger.opt(colors=True).debug("<magenta>Cut regex: '{}'</>", full_pattern)

        match = re.search(full_pattern, current_line)
        if match:
            cut_position = match.end()
            return current_line[cut_position:]

        return current_line

    def order_paragraphs_and_lines(self, ocr_result, filter_text):
        if self.debug_filtering:
            for p in ocr_result.paragraphs:
                lines_repr = []
                for line in p.lines:
                    line_text = self.get_line_text(line)
                    if line.writing_direction:
                        lines_repr.append(f'{line_text} writing_direction: {line.writing_direction}')
                    else:
                        lines_repr.append(line_text)
                logger.opt(colors=True).debug("<red>Engine paragraph: '{}' writing_direction: '{}'</>", lines_repr, p.writing_direction)

        # Wrap lines into dicts with extra metadata needed for reordering
        lines = self._create_line_dicts(ocr_result, filter_text)
        if not lines:
            final_paragraphs = []
        else:
            # Create new paragraphs
            paragraphs = self._create_paragraphs_from_lines(lines)

            # Optionally merge very close paragraphs
            merged_paragraphs = self._merge_close_paragraphs(paragraphs)

            # Group paragraphs into rows
            rows = self._group_paragraphs_into_rows(merged_paragraphs)

            # Reorder paragraphs in each row
            reordered_rows = self._reorder_paragraphs_in_rows(rows)

            # Order rows from top to bottom and flatten
            final_paragraphs = self._flatten_rows_to_paragraphs(reordered_rows)

        return OcrResult(
            image_properties=ocr_result.image_properties,
            engine_capabilities=ocr_result.engine_capabilities,
            paragraphs=final_paragraphs
        )

    def _create_line_dicts(self, ocr_result, filter_text):
        lines = []
        for paragraph in ocr_result.paragraphs:
            for line in paragraph.lines:
                if line.text is None:
                    line.text = self.get_line_text(line)
                if not line.text.strip():
                    continue

                normalized_text = ''.join(self.cj_regex.findall(line.text))
                has_jp_text = normalized_text != ''
                has_kanji = has_jp_text and self.kanji_regex.search(normalized_text)

                if filter_text:
                    if self.language == 'ja':
                        if not has_jp_text:
                            continue
                    elif self.language == 'zh':
                        if not has_kanji:
                            continue
                    else:
                        normalized_text = self.regex.search(line.text)
                        if not normalized_text:
                            continue

                if line.writing_direction:
                    is_vertical = line.writing_direction == 'TOP_TO_BOTTOM'
                    is_rtl = line.writing_direction == 'RIGHT_TO_LEFT'
                elif paragraph.writing_direction:
                    is_vertical = paragraph.writing_direction == 'TOP_TO_BOTTOM'
                    is_rtl = paragraph.writing_direction == 'RIGHT_TO_LEFT'
                else:
                    is_vertical = self._is_line_vertical(line, ocr_result.image_properties)
                    is_rtl = (not is_vertical) and self.language in ('ar', 'he')

                line_dimension = line.bounding_box.height if is_vertical else line.bounding_box.width
                char_count = len(line.text)
                character_size = line_dimension / char_count

                lines.append({
                    'line_obj': line,
                    'is_vertical': is_vertical,
                    'is_rtl': is_rtl,
                    'character_size': character_size,
                    'has_jp_text': has_jp_text,
                    'has_kanji': has_kanji,
                    'is_furigana': False,
                    'paragraph_id': None
                })

        return lines

    def _create_paragraphs_from_lines(self, lines):
        grouped = set()
        all_paragraphs = []

        def _group_lines(is_vertical, is_rtl):
            indices = [
                i for i, line in enumerate(lines)
                if (line['is_vertical'] in (is_vertical, None))
                and (line['is_rtl'] == is_rtl)
                and i not in grouped
            ]

            if len(indices) < 2:
                return

            if is_vertical:
                get_start = lambda l: l['line_obj'].bounding_box.top
                get_end = lambda l: l['line_obj'].bounding_box.bottom
            elif is_rtl:
                get_start = lambda l: l['line_obj'].bounding_box.right
                get_end = lambda l: l['line_obj'].bounding_box.left
            else:
                get_start = lambda l: l['line_obj'].bounding_box.left
                get_end = lambda l: l['line_obj'].bounding_box.right

            components = self._find_connected_components(
                items=[lines[i] for i in indices],
                should_connect=lambda l1, l2: self._should_group_in_same_paragraph(l1, l2, is_vertical),
                get_start_coord=get_start,
                get_end_coord=get_end
            )

            for component in components:
                if len(component) > 1:
                    original_indices = [indices[i] for i in component]
                    paragraph_lines = [lines[i] for i in original_indices]
                    new_paragraph = self._create_paragraph_from_lines(paragraph_lines, is_vertical, False)
                    all_paragraphs.append(new_paragraph)
                    grouped.update(original_indices)

        _group_lines(True, False)
        _group_lines(False, True)
        _group_lines(False, False)

        # Create paragraphs out of ungrouped lines
        ungrouped_lines = [line for i, line in enumerate(lines) if i not in grouped]
        for line in ungrouped_lines:
            new_paragraph = self._create_paragraph_from_lines([line], None, False)
            all_paragraphs.append(new_paragraph)

        return all_paragraphs

    def _create_paragraph_from_lines(self, lines, is_vertical, merging_step):
        if len(lines) > 1:
            if is_vertical:
                lines = sorted(lines, key=lambda x: x['line_obj'].bounding_box.right, reverse=True)
            else:
                lines = sorted(lines, key=lambda x: x['line_obj'].bounding_box.top)

            lines = self._merge_overlapping_lines(lines, is_vertical)

            if not merging_step and self.furigana_filter:
                lines = self._furigana_filter(lines, is_vertical)

            line_objs = [l['line_obj'] for l in lines]

            left = min(l.bounding_box.left for l in line_objs)
            right = max(l.bounding_box.right for l in line_objs)
            top = min(l.bounding_box.top for l in line_objs)
            bottom = max(l.bounding_box.bottom for l in line_objs)

            new_bbox = BoundingBox(
                center_x=(left + right) / 2,
                center_y=(top + bottom) / 2,
                width=right - left,
                height=bottom - top
            )

            writing_direction = 'TOP_TO_BOTTOM' if is_vertical else ('RIGHT_TO_LEFT' if lines[0]['is_rtl'] else 'LEFT_TO_RIGHT')
        else:
            line_objs = [lines[0]['line_obj']]
            new_bbox = lines[0]['line_obj'].bounding_box
            writing_direction = 'TOP_TO_BOTTOM' if lines[0]['is_vertical'] else ('RIGHT_TO_LEFT' if lines[0]['is_rtl'] else 'LEFT_TO_RIGHT')

        paragraph = Paragraph(
            bounding_box=new_bbox,
            lines=line_objs,
            writing_direction=writing_direction
        )

        if not merging_step:
            if is_vertical:
                largest_line = max(lines, key=lambda x: x['line_obj'].bounding_box.width)
            else:
                largest_line = max(lines, key=lambda x: x['line_obj'].bounding_box.height)

            return {
                'paragraph_obj': paragraph,
                'character_size': largest_line['character_size']
            }

        paragraph_ids = [line['paragraph_id'] for line in lines if line['paragraph_id'] is not None]
        if len(set(paragraph_ids)) <= 1:
            return paragraph
        return None

    def _should_group_in_same_paragraph(self, line1, line2, is_vertical):
        bbox1 = line1['line_obj'].bounding_box
        bbox2 = line2['line_obj'].bounding_box

        character_size = max(line1['character_size'], line2['character_size'])

        if is_vertical:
            horizontal_distance = self._calculate_horizontal_distance(bbox1, bbox2)
            line_width = max(bbox1.width, bbox2.width)

            if not (horizontal_distance < line_width * 2):
                return False

            if (bbox1.top - bbox2.top) < (2 * character_size):
                return True
        else:
            vertical_distance = self._calculate_vertical_distance(bbox1, bbox2)
            max_line_height = max(bbox1.height, bbox2.height)

            if not (vertical_distance < max_line_height * 2):
                return False

            if line1['is_rtl']:
                coord1 = bbox2.right
                coord2 = bbox1.right
            else:
                coord1 = bbox1.left
                coord2 = bbox2.left

            if (coord1 - coord2) < (2 * character_size):
                return True

            if self.support_center_aligned_text:
                horizontal_overlap = self._check_horizontal_overlap(bbox1, bbox2)
                if horizontal_overlap > 0.9:
                    return True

        if len(self._furigana_filter([line1, line2], is_vertical)) == 1:
            line1['is_furigana'] = True
            return True

        return False

    def _merge_overlapping_lines(self, lines, is_vertical):
        if len(lines) < 2:
            return lines

        merged = []
        used_indices = set()

        for i, current_line in enumerate(lines):
            if i in used_indices:
                continue

            # Start with the current line
            merge_group = [current_line]
            used_indices.add(i)
            last_line_in_group = current_line

            # Check subsequent lines in order
            for j, candidate_line in enumerate(lines[i+1:], i+1):
                if j in used_indices:
                    continue

                # Only check if candidate should merge with the last line in our current group
                if self._should_merge_lines(last_line_in_group, candidate_line, is_vertical):
                    merge_group.append(candidate_line)
                    used_indices.add(j)
                    last_line_in_group = candidate_line  # Update last line for next comparison

            # Merge all lines in the group into one
            if len(merge_group) > 1:
                merged_line = self._merge_multiple_lines(merge_group, is_vertical)
                merged.append(merged_line)
                if self.debug_filtering:
                    logger.opt(colors=True).debug("<green>Merged lines: '{}' vertical: '{}'</>", [line['line_obj'].text for line in merge_group], is_vertical)
            else:
                merged.append(current_line)

        return merged

    def _merge_multiple_lines(self, lines, is_vertical):
        is_rtl = lines[0]['is_rtl']

        if is_vertical:
            # Sort lines by y-coordinate (top to bottom)
            sort_key = lambda line: line['line_obj'].bounding_box.center_y
            reverse_sort = False
        else:
            # Sort lines by x-coordinate (right to left if RTL, else left to right)
            sort_key = lambda line: line['line_obj'].bounding_box.center_x
            reverse_sort = is_rtl

        lines = sorted(lines, key=sort_key, reverse=reverse_sort)

        text_sorted = ''
        words_sorted = []
        bboxes = []
        no_space_size = 0.0
        has_jp_text = False
        has_kanji = False
        is_furigana = False
        for line in lines:
            text_sorted += line['line_obj'].text
            words_sorted.extend(line['line_obj'].words)
            bboxes.append(line['line_obj'].bounding_box)
            line_dimension = line['line_obj'].bounding_box.height if is_vertical else line['line_obj'].bounding_box.width
            no_space_size += line_dimension
            if line['has_jp_text']:
                has_jp_text = True
            if line['is_furigana'] and not has_kanji:
                is_furigana = True
            if line['has_kanji']:
                is_furigana = False
                has_kanji = True
        character_size = no_space_size / len(text_sorted)

        left = min(bbox.left for bbox in bboxes)
        right = max(bbox.right for bbox in bboxes)
        top = min(bbox.top for bbox in bboxes)
        bottom = max(bbox.bottom for bbox in bboxes)

        new_bbox = BoundingBox(
            center_x=(left + right) / 2,
            center_y=(top + bottom) / 2,
            width=right - left,
            height=bottom - top
        )

        # Create new merged line
        merged_line = Line(
            bounding_box=new_bbox,
            words=words_sorted,
            text=text_sorted
        )

        return {
            'line_obj': merged_line,
            'is_vertical': is_vertical,
            'is_rtl': is_rtl,
            'character_size': character_size,
            'has_jp_text': has_jp_text,
            'has_kanji': has_kanji,
            'is_furigana': is_furigana,
            'paragraph_id': None
        }

    def _should_merge_lines(self, line1, line2, is_vertical):
        bbox1 = line1['line_obj'].bounding_box
        bbox2 = line2['line_obj'].bounding_box

        if is_vertical:
            horizontal_overlap = self._check_horizontal_overlap(bbox1, bbox2)
            vertical_overlap = self._check_vertical_overlap(bbox1, bbox2)

            return horizontal_overlap > 0.8 and vertical_overlap < 0.4

        else:
            vertical_overlap = self._check_vertical_overlap(bbox1, bbox2)
            horizontal_overlap = self._check_horizontal_overlap(bbox1, bbox2)

            return vertical_overlap > 0.8 and horizontal_overlap < 0.4

    def _furigana_filter(self, lines, is_vertical):
        filtered_lines = []
        for i, line in enumerate(lines):
            if i >= len(lines) - 1:
                filtered_lines.append(line)
                continue

            next_line = lines[i + 1]

            if not (line['has_jp_text'] and next_line['has_jp_text']):
                filtered_lines.append(line)
                continue
            if line['has_kanji']:
                filtered_lines.append(line)
                continue
            if not next_line['has_kanji']:
                filtered_lines.append(line)
                continue
            if next_line['is_furigana']:
                filtered_lines.append(line)
                continue
            if line['is_furigana']:
                continue

            current_line_text = line['line_obj'].text
            current_line_bbox = line['line_obj'].bounding_box
            next_line_text = next_line['line_obj'].text
            next_line_bbox = next_line['line_obj'].bounding_box

            logger.opt(colors=True).debug("<magenta>Furigana check line: '{}' against line: '{}' vertical: '{}'</>", current_line_text, next_line_text, is_vertical)

            if is_vertical:
                min_h_distance = abs(next_line_bbox.width - current_line_bbox.width) / 2
                max_h_distance = next_line_bbox.width + (current_line_bbox.width / 2)
                min_v_overlap = 0.4

                horizontal_distance = current_line_bbox.center_x - next_line_bbox.center_x
                vertical_overlap = self._check_vertical_overlap(current_line_bbox, next_line_bbox)

                logger.opt(colors=True).debug(f"<magenta>Vertical position: min h.dist '{min_h_distance:.4f}' max h.dist '{max_h_distance:.4f}' h.dist '{horizontal_distance:.4f}' v.overlap '{vertical_overlap:.4f}'</>")

                passed_position_check = min_h_distance < horizontal_distance < max_h_distance and vertical_overlap > min_v_overlap
            else:
                min_v_distance = abs(next_line_bbox.height - current_line_bbox.height) / 2
                max_v_distance = next_line_bbox.height + (current_line_bbox.height / 2)
                min_h_overlap = 0.4

                vertical_distance = next_line_bbox.center_y - current_line_bbox.center_y
                horizontal_overlap = self._check_horizontal_overlap(current_line_bbox, next_line_bbox)

                logger.opt(colors=True).debug(f"<magenta>Horizontal position: min v.dist '{min_v_distance:.4f}' max v.dist '{max_v_distance:.4f}' v.dist '{vertical_distance:.4f}' h.overlap '{horizontal_overlap:.4f}'</>")

                passed_position_check = min_v_distance < vertical_distance < max_v_distance and horizontal_overlap > min_h_overlap

            if not passed_position_check:
                filtered_lines.append(line)
                continue

            if is_vertical:
                height_threshold = next_line['character_size'] * 0.85
                passed_size_check = line['character_size'] < height_threshold
                logger.opt(colors=True).debug(f"<magenta>Vertical height: kanji '{next_line['character_size']:.4f}' kana '{line['character_size']:.4f}' max kana '{height_threshold:.4f}'</>")
            else:
                height_threshold = next_line_bbox.height * 0.85
                passed_size_check = current_line_bbox.height < height_threshold
                logger.opt(colors=True).debug(f"<magenta>Horizontal height: kanji '{next_line_bbox.height:.4f}' kana '{current_line_bbox.height:.4f}' max kana '{height_threshold:.4f}'</>")

            if not passed_size_check:
                filtered_lines.append(line)
                continue

            logger.opt(colors=True).debug("<yellow>Detected furigana line: '{}' next to line: '{}'</>", current_line_text, next_line_text)

        return filtered_lines

    def _merge_close_paragraphs(self, paragraphs):
        if (not self.merge_close_paragraphs) or len(paragraphs) < 2:
            return [p['paragraph_obj'] for p in paragraphs]

        merged_paragraphs = []

        def _merge_paragraphs(is_vertical):
            indices = [i for i, paragraph in enumerate(paragraphs) if ((paragraph['paragraph_obj'].writing_direction == 'TOP_TO_BOTTOM') == is_vertical)]

            if len(indices) == 0:
                return
            if len(indices) == 1:
                merged_paragraphs.append(paragraphs[indices[0]]['paragraph_obj'])
                return

            if is_vertical:
                get_start = lambda p: p['paragraph_obj'].bounding_box.left
                get_end = lambda p: p['paragraph_obj'].bounding_box.right
            else:
                get_start = lambda p: p['paragraph_obj'].bounding_box.top
                get_end = lambda p: p['paragraph_obj'].bounding_box.bottom

            components = self._find_connected_components(
                items=[paragraphs[i] for i in indices],
                should_connect=lambda p1, p2: self._should_merge_close_paragraphs(p1, p2, is_vertical),
                get_start_coord=get_start,
                get_end_coord=get_end
            )

            for component in components:
                original_indices = [indices[i] for i in component]
                if len(component) == 1:
                    merged_paragraphs.append(paragraphs[original_indices[0]]['paragraph_obj'])
                else:
                    component_paragraphs = [paragraphs[i] for i in original_indices]
                    if self.debug_filtering:
                        logger.opt(colors=True).debug("<green>Trying to merge paragraphs vertical: '{}'</>", is_vertical)
                        for p in component_paragraphs:
                            logger.opt(colors=True).debug("<green>    Paragraph: '{}'</>", [line.text for line in p['paragraph_obj'].lines])
                    merged_paragraph = self._merge_multiple_paragraphs(component_paragraphs, is_vertical)
                    if merged_paragraph:
                        if self.debug_filtering:
                            logger.opt(colors=True).debug('<green>Merged paragraphs!</>', is_vertical)
                        merged_paragraphs.append(merged_paragraph)
                    else:
                        merged_paragraphs.extend([p['paragraph_obj'] for p in component_paragraphs])

        _merge_paragraphs(True)
        _merge_paragraphs(False)

        return merged_paragraphs

    def _should_merge_close_paragraphs(self, paragraph1, paragraph2, is_vertical):
        bbox1 = paragraph1['paragraph_obj'].bounding_box
        bbox2 = paragraph2['paragraph_obj'].bounding_box

        character_size = max(paragraph1['character_size'], paragraph2['character_size'])

        if is_vertical:
            vertical_distance = self._calculate_vertical_distance(bbox1, bbox2)
            horizontal_overlap = self._check_horizontal_overlap(bbox1, bbox2)

            return vertical_distance <= 2 * character_size and horizontal_overlap > 0.9
        else:
            if paragraph1['paragraph_obj'].writing_direction != paragraph2['paragraph_obj'].writing_direction:
                return False

            horizontal_distance = self._calculate_horizontal_distance(bbox1, bbox2)
            vertical_overlap = self._check_vertical_overlap(bbox1, bbox2)

            return horizontal_distance <= 3 * character_size and vertical_overlap > 0.9

    def _merge_multiple_paragraphs(self, paragraphs, is_vertical):
        merged_lines = []
        paragraph_id = 0
        for p in paragraphs:
            paragraph_id += 1
            for line in p['paragraph_obj'].lines:
                merged_lines.append({
                    'line_obj': line,
                    'is_vertical': is_vertical,
                    'is_rtl': p['paragraph_obj'].writing_direction == 'RIGHT_TO_LEFT',
                    'character_size': 0.0,
                    'has_jp_text': False,
                    'has_kanji': False,
                    'is_furigana': False,
                    'paragraph_id': paragraph_id
                })

        return self._create_paragraph_from_lines(merged_lines, is_vertical, True)

    def _group_paragraphs_into_rows(self, paragraphs):
        if len(paragraphs) < 2:
            is_vertical_or_rtl = paragraphs[0].writing_direction != 'LEFT_TO_RIGHT'
            return [{'paragraphs': paragraphs, 'is_vertical_or_rtl': is_vertical_or_rtl}]

        components = self._find_connected_components(
            items=paragraphs,
            should_connect=lambda p1, p2: self._check_vertical_overlap(p1.bounding_box, p2.bounding_box) > 0.2,
            get_start_coord=lambda p: p.bounding_box.top,
            get_end_coord=lambda p: p.bounding_box.bottom
        )

        rows = []
        for component in components:
            row_paragraphs = [paragraphs[i] for i in component]
            vertical_or_rtl_count = sum(1 for p in row_paragraphs if p.writing_direction != 'LEFT_TO_RIGHT')
            is_vertical_or_rtl = vertical_or_rtl_count * 2 >= len(row_paragraphs)

            rows.append({
                'paragraphs': row_paragraphs,
                'is_vertical_or_rtl': is_vertical_or_rtl
            })

        return rows

    def _reorder_paragraphs_in_rows(self, rows):
        reordered_rows = []

        for row in rows:
            paragraphs = row['paragraphs']
            is_vertical_or_rtl = row['is_vertical_or_rtl']

            if len(paragraphs) < 2:
                reordered_rows.append(row)
                continue

            # Sort paragraphs by x-coordinate (left edge)
            paragraphs_sorted = sorted(paragraphs, key=lambda p: p.bounding_box.left)

            if is_vertical_or_rtl:
                # Reverse the entire order for predominantly vertical rows
                paragraphs_sorted.reverse()

            # Further reorder contiguous blocks with different orientation
            final_order = self._reorder_mixed_orientation_blocks(paragraphs_sorted, is_vertical_or_rtl)

            reordered_rows.append({
                'paragraphs': final_order,
                'is_vertical_or_rtl': is_vertical_or_rtl
            })

        return reordered_rows

    def _reorder_mixed_orientation_blocks(self, paragraphs, row_is_vertical_or_rtl):
        if len(paragraphs) < 2:
            return paragraphs

        result = []
        current_block = [paragraphs[0]]
        current_orientation = paragraphs[0].writing_direction != 'LEFT_TO_RIGHT'

        for para in paragraphs[1:]:
            para_orientation = para.writing_direction != 'LEFT_TO_RIGHT'

            if para_orientation == current_orientation:
                current_block.append(para)
            else:
                # Process the completed block
                if current_orientation != row_is_vertical_or_rtl:
                    # Reverse blocks that don't match row orientation
                    current_block.reverse()
                result.extend(current_block)

                # Start new block
                current_block = [para]
                current_orientation = para_orientation

        # Process the last block
        if current_orientation != row_is_vertical_or_rtl:
            current_block.reverse()
        result.extend(current_block)

        return result

    def _flatten_rows_to_paragraphs(self, rows):
        rows_sorted = sorted(rows, key=lambda r: min(p.bounding_box.top for p in r['paragraphs']))

        if self.debug_filtering:
            for r in rows_sorted:
                logger.opt(colors=True).debug("<green>Row vertical_or_rtl: '{}'</>", r['is_vertical_or_rtl'])
                for p in r['paragraphs']:
                    logger.opt(colors=True).debug("<green>    Paragraph: '{}' writing_direction: '{}'</>", [line.text for line in p.lines], p.writing_direction)

        all_paragraphs = []
        for row in rows_sorted:
            all_paragraphs.extend(row['paragraphs'])

        return all_paragraphs

    def _calculate_horizontal_distance(self, bbox1, bbox2):
        if bbox1.right < bbox2.left:
            return bbox2.left - bbox1.right
        elif bbox2.right < bbox1.left:
            return bbox1.left - bbox2.right
        else:
            return 0.0

    def _calculate_vertical_distance(self, bbox1, bbox2):
        if bbox1.bottom < bbox2.top:
            return bbox2.top - bbox1.bottom
        elif bbox2.bottom < bbox1.top:
            return bbox1.top - bbox2.bottom
        else:
            return 0.0

    def _is_line_vertical(self, line, image_properties):
        # For very short lines (less than 3 characters), undefined orientation
        if len(line.text) < 3:
            return None

        bbox = line.bounding_box
        pixel_width = bbox.width * image_properties.width
        pixel_height = bbox.height * image_properties.height

        aspect_ratio = pixel_width / pixel_height
        return aspect_ratio < 0.8

    def _check_horizontal_overlap(self, bbox1, bbox2):
        left1 = bbox1.left
        right1 = bbox1.right
        left2 = bbox2.left
        right2 = bbox2.right

        overlap_left = max(left1, left2)
        overlap_right = min(right1, right2)

        if overlap_right <= overlap_left:
            return 0.0

        overlap_width = overlap_right - overlap_left
        smaller_width = min(bbox1.width, bbox2.width)

        return overlap_width / smaller_width if smaller_width > 0 else 0.0

    def _check_vertical_overlap(self, bbox1, bbox2):
        top1 = bbox1.top
        bottom1 = bbox1.bottom
        top2 = bbox2.top
        bottom2 = bbox2.bottom

        overlap_top = max(top1, top2)
        overlap_bottom = min(bottom1, bottom2)

        if overlap_bottom <= overlap_top:
            return 0.0

        overlap_height = overlap_bottom - overlap_top
        smaller_height = min(bbox1.height, bbox2.height)

        return overlap_height / smaller_height if smaller_height > 0 else 0.0

    def _find_connected_components(self, items, should_connect, get_start_coord, get_end_coord):
        # Build graph using sweep-line algorithm
        graph = {i: [] for i in range(len(items))}

        # Sort items by appropriate coordinate
        first_start = get_start_coord(items[0])
        first_end = get_end_coord(items[0])
        is_reverse_sweep = first_start > first_end

        sorted_items = sorted(
            [(i, items[i]) for i in range(len(items))],
            key=lambda x: get_start_coord(x[1]),
            reverse=is_reverse_sweep
        )

        active_items = []  # (index, item, end_coordinate)

        for original_idx, item in sorted_items:
            current_start = get_start_coord(item)
            line_end = get_end_coord(item)

            # Remove items that are no longer overlapping
            if is_reverse_sweep:
                active_items = [
                    (active_idx, active_item, active_end)
                    for active_idx, active_item, active_end in active_items
                    if active_end < current_start
                ]
            else:
                active_items = [
                    (active_idx, active_item, active_end)
                    for active_idx, active_item, active_end in active_items
                    if active_end > current_start
                ]

            # Check current item against all active items
            for active_idx, active_item, _ in active_items:
                if should_connect(item, active_item):
                    graph[original_idx].append(active_idx)
                    graph[active_idx].append(original_idx)

            # Add current item to active list
            active_items.append((original_idx, item, line_end))

        # Find connected components using BFS
        visited = set()
        connected_components = []

        for i in range(len(items)):
            if i not in visited:
                component = []
                queue = collections.deque([i])
                visited.add(i)
                while queue:
                    node = queue.popleft()
                    component.append(node)
                    for neighbor in graph[node]:
                        if neighbor not in visited:
                            visited.add(neighbor)
                            queue.append(neighbor)
                connected_components.append(component)

        return connected_components

    def _create_changed_regions_image(self, pil_image, changed_lines, pil_image_2, changed_lines_2, margin=5):
        def crop_image(image, lines):
            img_width, img_height = image.size

            regions = []
            for line in lines:
                bbox = line.bounding_box
                x1 = (bbox.center_x - bbox.width/2) * img_width - margin
                y1 = (bbox.center_y - bbox.height/2) * img_height - margin
                x2 = (bbox.center_x + bbox.width/2) * img_width + margin
                y2 = (bbox.center_y + bbox.height/2) * img_height + margin

                x1 = max(0, int(x1))
                y1 = max(0, int(y1))
                x2 = min(img_width, int(x2))
                y2 = min(img_height, int(y2))

                if x2 > x1 and y2 > y1:
                    regions.append((x1, y1, x2, y2))

            if not regions:
                return None

            overall_x1 = min(x1 for x1, y1, x2, y2 in regions)
            overall_y1 = min(y1 for x1, y1, x2, y2 in regions)
            overall_x2 = max(x2 for x1, y1, x2, y2 in regions)
            overall_y2 = max(y2 for x1, y1, x2, y2 in regions)

            return image.crop((overall_x1, overall_y1, overall_x2, overall_y2))

        # Handle the case where changed_lines is empty and previous_result is provided
        if (not pil_image) and pil_image_2:
            cropped_2 = crop_image(pil_image_2, changed_lines_2)
            return cropped_2

        # Handle the case where both current and previous results are present
        elif pil_image and pil_image_2:
            # Crop both images
            cropped_1 = crop_image(pil_image, changed_lines)
            cropped_2 = crop_image(pil_image_2, changed_lines_2)

            if cropped_1 is None and cropped_2 is None:
                return None
            elif cropped_1 is None:
                return cropped_2
            elif cropped_2 is None:
                return cropped_1

            # Stitch vertically with previous_result on top
            total_width = max(cropped_1.width, cropped_2.width)
            total_height = cropped_1.height + cropped_2.height

            # Create a new image with white background
            stitched_image = Image.new('RGB', (total_width, total_height), 'white')

            # Paste previous (top) and current (bottom) images, centered horizontally
            prev_x_offset = (total_width - cropped_2.width) // 2
            stitched_image.paste(cropped_2, (prev_x_offset, 0))

            curr_x_offset = (total_width - cropped_1.width) // 2
            stitched_image.paste(cropped_1, (curr_x_offset, cropped_2.height))

            return stitched_image
        elif pil_image:
            return crop_image(pil_image, changed_lines)
        else:
            return None
