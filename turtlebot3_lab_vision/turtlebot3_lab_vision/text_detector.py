"""
Textdetection (OCR) with Tesseract
"""

from dataclasses import dataclass

import cv2
import pytesseract
import numpy as np

@dataclass
class TextDetection:
    """A recognized word with confidence and bounding box (original pixels)"""

    text: str
    conf: float
    x: int
    y: int
    w: int
    h: int
    line_id: tuple = (0, 0, 0)


@dataclass
class TextLine:
    """A line of text consisting of several words"""

    text: str
    conf: float
    x: int
    y: int
    w: int
    h: int


def group_lines(words):
    """Groups words from the same tesseract line together (left to right)"""
    groups = {}
    for word in words:
        groups.setdefault(word.line_id, []).append(word)
    lines = []
    for items in groups.values():
        items.sort(key=lambda w: w.x)
        x0 = min(w.x for w in items)
        y0 = min(w.y for w in items)
        x1 = max(w.x + w.w for w in items)
        y1 = max(w.y + w.h for w in items)
        lines.append(TextLine(
            ' '.join(w.text for w in items),
            sum(w.conf for w in items) / len(items), x0, y0, x1 - x0, y1 - y0))
    return lines


def preprocess(bgr, scale=2.0):
    """Grayscale, upscale, and Otsu binarization improve OCR."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def detect_text(bgr, lang='deu+eng', min_conf=60.0, scale=2.0):
    """Reads words from the image and filters out uncertain matches"""
    binary = preprocess(bgr, scale)
    # psm 6 = "uniform text block"; image_to_data provides boxes + confidence levels
    data = pytesseract.image_to_data(
        binary, lang=lang, config='--psm 6', output_type=pytesseract.Output.DICT)
    words = []
    for i, text in enumerate(data['text']):
        text = text.strip()
        conf = float(data['conf'][i])
        if text and conf >= min_conf:
            words.append(TextDetection(
                text, conf,
                int(data['left'][i] / scale), int(data['top'][i] / scale),
                int(data['width'][i] / scale), int(data['height'][i] / scale),
                (data['block_num'][i], data['par_num'][i], data['line_num'][i])))
    return words