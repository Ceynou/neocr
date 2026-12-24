"""AnimeText-OCR label artefacts shared by readers trained on that dataset.

The dataset labels unreadable crops with one fixed sentence; sequence readers
trained on it (manga-ocr-ar, manga-ocr-CPT) emit it, or a garbled copy, for
artwork, specks and other crops without text.
"""

import unicodedata
from difflib import SequenceMatcher

PLACEHOLDER = 'タクシー運転手さん一番うまい店に連れてって!'


def is_placeholder(text):
    text = unicodedata.normalize('NFKC', ''.join(text.split()))
    return len(text) >= 8 and SequenceMatcher(None, text, PLACEHOLDER, autojunk=False).ratio() >= 0.75
