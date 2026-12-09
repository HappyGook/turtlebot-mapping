"""Sammelt Detektionen zu Landmarken (ohne ROS)."""
from dataclasses import dataclass
import math


@dataclass
class Landmark:
    """Ein Objekt in der Karte (gemittelte Position)."""

    id: int
    kind: str      # 'color' oder 'text'
    label: str     # z. B. 'red' oder das gelesene Wort
    x: float
    y: float
    count: int = 1

    def update(self, x, y):
        """Laufender Mittelwert über alle Sichtungen."""
        self.count += 1
        self.x += (x - self.x) / self.count
        self.y += (y - self.y) / self.count


class LandmarkMap:
    """Ordnet neue Sichtungen vorhandenen Landmarken zu oder legt neue an."""

    def __init__(self, merge_radius=0.3):
        self.merge_radius = merge_radius
        self._items = []
        self._next_id = 0

    def add(self, kind, label, x, y):
        """Fügt eine Sichtung hinzu und gibt die betroffene Landmarke zurück."""
        best, best_dist = None, self.merge_radius
        for lm in self._items:
            if lm.kind != kind or lm.label != label:
                continue
            dist = math.hypot(lm.x - x, lm.y - y)
            if dist <= best_dist:
                best, best_dist = lm, dist
        if best is not None:
            best.update(x, y)
            return best
        best = Landmark(self._next_id, kind, label, x, y)
        self._next_id += 1
        self._items.append(best)
        return best

    def confirmed(self, min_sightings):
        """Landmarken mit genug Sichtungen. `min_sightings`: dict je Art."""
        return [lm for lm in self._items
                if lm.count >= min_sightings.get(lm.kind, 1)]

    def clear(self):
        """Verwirft alle Landmarken."""
        self._items.clear()
        self._next_id = 0


def valid_color_box(det, image_width, min_aspect=0.5, min_fill=0.6, margin=5):
    """Prüft, ob eine Farbdetektion ein gefülltes, ganz sichtbares Quadrat ist."""
    w, h = det['w'], det['h']
    if w <= 0 or h <= 0:
        return False
    aspect = min(w, h) / max(w, h)
    fill = det['area'] / (w * h)
    at_edge = det['x'] < margin or det['x'] + w > image_width - margin
    return aspect >= min_aspect and fill >= min_fill and not at_edge


def valid_text(text, min_len=3, min_alnum_ratio=0.6):
    """Filtert OCR-Müll: Mindestlänge und Anteil von Buchstaben/Ziffern."""
    if len(text) < min_len:
        return False
    return sum(c.isalnum() for c in text) / len(text) >= min_alnum_ratio