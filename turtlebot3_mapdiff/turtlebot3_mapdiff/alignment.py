"""Align a fresh map onto an old one using the wall cells of both (no ROS in here).

Brute-force search: for each rotation (coarse 2 deg steps over 360, then 0.5 deg
around the best) cv2.matchTemplate finds the best shift.
"""
import math

import cv2
import numpy as np


def align(old_walls, new_walls):
    """Find where the new map lies in the old one.

    old_walls, new_walls: boolean wall masks (rows = y, cols = x).
    Returns the 2x3 pixel warp old -> new (what cv2.warpAffine expects with WARP_INVERSE_MAP).
    """
    a = cv2.GaussianBlur(old_walls.astype(np.float32), (5, 5), 0)
    b = cv2.GaussianBlur(new_walls.astype(np.float32), (5, 5), 0)
    # put b in the middle of a square canvas big enough to rotate it without cropping
    hb, wb = b.shape
    d = int(math.hypot(hb, wb)) + 2
    bx, by = (d - wb) // 2, (d - hb) // 2
    canvas = np.zeros((d, d), np.float32)
    canvas[by:by + hb, bx:bx + wb] = b
    # pad a so b may also hang over its edges (new map can cover unmapped area)
    a_pad = cv2.copyMakeBorder(a, d, d, d, d, cv2.BORDER_CONSTANT, value=0)

    def best_of(angles):  # -> (score, angle, rotation matrix, shift) of the best angle
        best = None
        for deg in angles:
            rot = cv2.getRotationMatrix2D((d / 2, d / 2), float(deg), 1.0)
            score = cv2.matchTemplate(a_pad, cv2.warpAffine(canvas, rot, (d, d)), cv2.TM_CCORR)
            _, val, _, loc = cv2.minMaxLoc(score)
            if best is None or val > best[0]:
                best = (val, deg, rot, loc)
        return best

    coarse = best_of(np.arange(0.0, 360.0, 2.0))[1]
    _, _, rot, loc = best_of(np.arange(coarse - 1.5, coarse + 1.6, 0.5))
    # chain: new pixel -> canvas -> rotated canvas -> padded old -> old
    new_to_old = rot.copy()
    new_to_old[:, 2] += rot[:, :2] @ [bx, by] + np.array(loc) - d
    return cv2.invertAffineTransform(new_to_old)


def warp_to_pose(warp, old_origin, new_origin, res):
    """Turn the pixel warp (old -> new) into the pose (x, y, yaw) of the new map frame in the old one."""
    # pixel (u, v) centre -> world: origin + res * (u + 0.5, v + 0.5)
    R = warp[:, :2].T.astype(float)
    t = old_origin + 0.5 * res - R @ (new_origin + res * (warp[:, 2] + 0.5))
    return float(t[0]), float(t[1]), math.atan2(R[1, 0], R[0, 0])
