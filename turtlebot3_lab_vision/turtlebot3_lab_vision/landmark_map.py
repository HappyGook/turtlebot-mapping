"""Collects detections on landmarks (without ROS)"""
from dataclasses import dataclass, field
import math
import difflib


@dataclass
class Landmark:
    """An object on the map (average position)"""

    id: int
    kind: str      # 'color' oder 'text'
    label: str     # Farbe bzw. die Lesung mit den meisten Stimmen
    x: float
    y: float
    count: int = 1
    votes: dict = field(default_factory=dict)

    def update(self, x, y, label=None, weight=1.0):
        """Running average of the position, plus one vote for the label"""
        self.count += 1
        self.x += (x - self.x) / self.count
        self.y += (y - self.y) / self.count
        if label is not None:
            self.vote(label, weight)

    def vote(self, label, weight):
        """Similar readings (>= 80%) count for the same variant"""
        for key in self.votes:
            if difflib.SequenceMatcher(None, key.lower(), label.lower()).ratio() >= 0.8:
                label = key
                break
        self.votes[label] = self.votes.get(label, 0.0) + weight
        self.label = max(self.votes, key=self.votes.get)


class LandmarkMap:
    """Assigns new sightings to existing landmarks or creates new ones"""

    def __init__(self, merge_radius=0.3, text_merge_radius=0.6):
        self.radius = {'color': merge_radius, 'text': text_merge_radius}
        self._items = []
        self._next_id = 0

    def add(self, kind, label, x, y, weight=1.0):
        """Adds a sighting and returns the affected landmark."""
        x, y = float(x), float(y)
        radius = self.radius[kind]
        best, best_dist = None, radius
        for lm in self._items:
            if lm.kind != kind:
                continue
            if kind == 'color' and lm.label != label:
                continue          # For Colors: same color necessary
            dist = math.hypot(lm.x - x, lm.y - y)   # For Text: only position counts 
            if dist <= best_dist:
                best, best_dist = lm, dist
        if best is not None:
            best.update(x, y, label if kind == 'text' else None, weight)
            return best
        best = Landmark(self._next_id, kind, label, x, y, votes={label: weight})
        self._next_id += 1
        self._items.append(best)
        return best

    def confirmed(self, min_sightings):
        """Landmarks with sufficient sightings. `min_sightings`: dict per type"""
        return [lm for lm in self._items
                if lm.count >= min_sightings.get(lm.kind, 1)]

    def clear(self):
        """Verwirft alle Landmarken."""
        self._items.clear()
        self._next_id = 0


def valid_color_box(det, image_width, min_aspect=0.5, min_fill=0.6, margin=5):
    """Checks if a color detection is a filled, fully visible square."""
    w, h = det['w'], det['h']
    if w <= 0 or h <= 0:
        return False
    aspect = min(w, h) / max(w, h)
    fill = det['area'] / (w * h)
    at_edge = det['x'] < margin or det['x'] + w > image_width - margin
    return aspect >= min_aspect and fill >= min_fill and not at_edge


def valid_text(text, min_len=3, min_alnum_ratio=0.6):
    """Filters OCR junk: Minimum length and proportion of letters/numbers"""
    if len(text) < min_len:
        return False
    return sum(c.isalnum() for c in text) / len(text) >= min_alnum_ratio