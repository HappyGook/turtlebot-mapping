"""Finds handwritten / printed text by its ink and reads it line by line (Tesseract).

Tesseract on the whole image is slow (up to 37 s on chairs and cables, bag
search_1229_1155) and misses tilted handwriting. So: find rows of letter-sized
strokes first (~10 ms), then read only those rows, straightened.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import os
import re

import cv2
import numpy as np
import pytesseract

os.environ.setdefault('OMP_THREAD_LIMIT', '1')   # several small calls instead of one big one

INK = 0.28            # a stroke is this much darker than the paper (in one colour channel)
VARIANTS = ((24, 'blur', 'eng'), (24, 'soft', None), (44, 'soft', 'eng'))   # height, style, lang

# letters that handwriting / OCR confuse, mapped to one representative
_LOOKALIKE = str.maketrans('0DQ4518|!7WVJ', 'OOOASIBIITNNI')
COMMON_WORDS = (
    'DAS DIE DER DEN DEM DES IST SIND WAR WAS WER WIE WO WANN WARUM WELCHE WELCHER WELCHES '
    'WIEVIEL VIELE VIEL EINE EIN EINEN EINEM EINER KEINE KEIN FRAGE ANTWORT NICHT UND ODER '
    'HAT HABEN KANN HEISST VON MIT IN IM AUF FÜR ZU ES ICH DU SIE WIR').split()


@dataclass
class TextRegion:
    """One sheet: rows of letter boxes (x, y, w, h) in pixels"""

    rows: list = field(default_factory=list)

    @property
    def box(self):
        a = np.array([c for row in self.rows for c in row])
        x, y = a[:, 0].min(), a[:, 1].min()
        return (int(x), int(y), int((a[:, 0] + a[:, 2]).max() - x),
                int((a[:, 1] + a[:, 3]).max() - y))

    @property
    def letters(self):
        return sum(len(row) for row in self.rows)


def ink_image(bgr):
    """0 = paper, 1 = black; also strong for coloured ink, weak for print from the back."""
    small = cv2.resize(bgr, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    paper = cv2.resize(cv2.GaussianBlur(paper, (9, 9), 0), (bgr.shape[1], bgr.shape[0]))
    ink = 1.0 - (bgr.astype(np.float32) + 1.0) / (paper.astype(np.float32) + 1.0)
    return np.clip(ink.max(axis=2), 0.0, 1.0), paper


def find_text(bgr, min_letters=4):
    """(regions, ink image); a region is a group of rows of letter-sized strokes"""
    ink, paper = ink_image(bgr)
    mask = (ink > INK).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    letters = [tuple(int(v) for v in s[:4]) for s in stats[1:] if _is_letter(s, mask, paper)]
    rows = _rows(sorted(letters))
    regions = []
    while rows:                                      # rows below each other = one sheet
        group, grown = [rows.pop(0)], True
        while grown:
            near = [r for r in rows if any(_stacked(r, g) for g in group)]
            grown = bool(near)
            group += near
            rows = [r for r in rows if r not in near]
        group.sort(key=lambda r: np.mean([c[1] + c[3] / 2.0 for c in r]))
        region = TextRegion(group)
        _, _, w, h = region.box
        if region.letters >= min_letters and max(len(r) for r in group) >= 3 and w >= 0.5 * h:
            regions.append(region)
    return sorted(regions, key=lambda r: -r.letters), ink


def _is_letter(stat, mask, paper):
    x, y, w, h, area = (int(v) for v in stat)
    if not 10 <= h <= 100 or w > 1.8 * h or area < 25 or (w > 0.35 * h and area > 0.75 * w * h):
        return False
    around = np.s_[max(0, y - 4):y + h + 4, max(0, x - 4):x + w + 4]
    pixels = paper[around][mask[around] == 0]
    return len(pixels) >= 10 and pixels.min(axis=1).mean() >= 60      # on bright paper


def _rows(letters):
    rows = []
    for c in letters:                                # left to right
        best = None
        for row in rows:
            b = row[-1]
            small, big = sorted((b[3], c[3]))
            shared = min(b[1] + b[3], c[1] + c[3]) - max(b[1], c[1])
            if small >= 0.45 * big and shared > 0.4 * small and c[0] - b[0] - b[2] < 2.2 * big:
                best = row
        if best is None:
            rows.append([c])
        else:
            best.append(c)
    return [row for row in rows if len(row) >= 2]


def _stacked(a, b):
    (ax, ay, aw, ah), (bx, by, bw, bh) = TextRegion([a]).box, TextRegion([b]).box
    height = np.median([c[3] for c in a + b])
    return min(ax + aw, bx + bw) > max(ax, bx) and \
        max(ay, by) - min(ay + ah, by + bh) < 1.6 * height


# ---------- Reading ----------
def straighten(ink, row, height, style):
    """Black on white image of one row, tilt removed, letters ``height`` px high"""
    a = np.array(row, float)
    size = np.median(a[:, 3])
    cx, cy = a[:, 0] + a[:, 2] / 2.0, a[:, 1] + a[:, 3] / 2.0
    slope = 0.0
    if len(row) >= 3 and np.ptp(cx) > 2.0 * size:
        slope = float(np.clip(np.polyfit(cx, cy, 1)[0], -0.4, 0.4))
    offset = np.median(cy - slope * cx)
    scale, half = height / size, 0.85 * max(size, 0.8 * a[:, 3].max())
    x0, x1 = a[:, 0].min() - 0.5 * size, (a[:, 0] + a[:, 2]).max() + 0.8 * size
    to_image = np.array([[1.0 / scale, 0.0, x0],
                         [slope / scale, 1.0 / scale, slope * x0 + offset - half]], np.float32)
    out = cv2.warpAffine(ink, to_image, (int((x1 - x0) * scale), int(2.0 * half * scale)),
                         flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=0)
    out = np.clip(out / 0.45, 0.0, 1.0)
    if style == 'blur':
        out = cv2.GaussianBlur(out, (5, 5), 0)
    return cv2.copyMakeBorder((255 * (1.0 - out)).astype(np.uint8), 12, 12, 12, 12,
                              cv2.BORDER_CONSTANT, value=255)


def _key(word):
    return word.upper().translate(_LOOKALIKE)


_WORD_OF_KEY = {_key(w): w for w in reversed(COMMON_WORDS)}


def clean_line(text, last=True):
    """Repairs look-alike characters: '045 15T EIVE' -> 'DAS IST EINE'"""
    words = text.replace('ı', 'I').split()
    letters = [c for c in ''.join(words) if c.isalpha()]
    if sum(c.isupper() for c in letters) >= 0.5 * len(letters):
        words = [w.upper() for w in words]
    out = []
    for i, word in enumerate(words):
        core = re.sub(r'^[^\w]+|[^\w?!.,:|]+$', '', word)
        end = i == len(words) - 1 and last
        mark = ''
        if end and i > 0 and core.upper() in ('7', 'T', '2', '?T', '?'):
            out.append('?')
            continue
        if end and i > 0 and core.upper() in ('I', '|', '1', 'L', '!') or word in ('!', '|!'):
            out.append('!')
            continue
        m = re.match(r'^(.*?)([?!.,:|]+)$', core)
        if m:
            core, mark = m.group(1), '?' if '?' in m.group(2) else m.group(2)[-1]
        if len(core) >= 2 and core.upper() not in COMMON_WORDS:
            known = _WORD_OF_KEY.get(_key(core))
            if known and (len(core) >= 3 or core.isalpha()):
                core = known if core.isupper() or not core.isalpha() else core
            elif any(c.isalpha() for c in core):     # digits inside a word are letters
                core = core.translate(str.maketrans('0451', 'OASI'))
        if core and any(c.isalnum() for c in core):
            out.append(core + mark.replace('|', '!'))
    return re.sub(r'\s+([?!])', r'\1', ' '.join(out))


def read_region(ink, region, lang='deu+eng', timeout=3.0, pool=None):
    """[(text, confidence 0..100)] per row: the reading most variants agree on"""
    jobs = [(row, i == len(region.rows) - 1, v) for i, row in enumerate(region.rows)
            for v in VARIANTS]

    def read(job):
        row, last, (height, style, variant_lang) = job
        try:
            data = pytesseract.image_to_data(
                straighten(ink, row, height, style), lang=variant_lang or lang,
                config='--psm 7', output_type=pytesseract.Output.DICT, timeout=timeout)
        except (RuntimeError, pytesseract.TesseractError):
            return '', 0.0                           # timeout or unreadable
        words = [(w, float(c)) for w, c in zip(data['text'], data['conf']) if w.strip()]
        if not words:
            return '', 0.0
        return (clean_line(' '.join(w for w, _ in words), last),
                sum(c for _, c in words) / len(words))

    if pool is None:
        with ThreadPoolExecutor(2) as own:
            results = list(own.map(read, jobs))
    else:
        results = list(pool.map(read, jobs))
    n = len(VARIANTS)
    return [_vote(results[i:i + n]) for i in range(0, len(results), n)]


def _vote(readings):
    votes = Counter()
    for text, conf in readings:
        if text:
            known = sum(w.strip('?!.,') in COMMON_WORDS for w in text.split()) / len(text.split())
            votes[text] += conf * (0.7 + 0.6 * known)
    if not votes:
        return '', 0.0
    text = votes.most_common(1)[0][0]
    support = [c for t, c in readings if t == text]
    share = len(support) / len(readings)
    return text, sum(support) / len(support) * (0.6 + 0.4 * share)
