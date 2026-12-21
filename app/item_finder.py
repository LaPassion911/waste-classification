"""Find the ONE item a person holds in front of the webcam, without the person (used by webcam_client.py).

Classical OpenCV steps, no training:
1. learn_scene(): average several frames WITHOUT an item: the empty scene. The colours of the head and the clothes are
   stored (positions from the face detector).
2. learn_hand(): frames with the EMPTY hand in the square: the colours of hand and sleeve, in the current light.
3. find(): what changed since step 1, minus the stored colours of the person -> the largest remaining object. Fingers in
   front of the object are painted over with the colours around them.
Limits: the person and the camera must keep still; an item with the colour of the hand, the clothes or the wall behind
it can be missed or cut off.
"""
from __future__ import annotations

import cv2
import numpy as np

N = 320               # working size (pixels)
BINS = (16, 24, 24)   # Lab colour table: L in steps of 6.25, a and b in steps of 3 (-36..36)
HAND_SHARE = 0.01     # a colour belongs to the hand when it fills this share of the hand pixels
LIGHT, COLOUR = 9, 5   # a pixel is new when its lightness or its colour differs by more than this
JOIN = 25             # parts of one item lie at most this far apart (pixels)
MIN_SHARE = 0.012     # smallest item, as a share of the square


def _lab(img: np.ndarray) -> np.ndarray:
    """Lab colours as floats: L 0..100, a and b centred on 0."""
    return cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def _small(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.resize(img, (N, N), interpolation=cv2.INTER_AREA), (5, 5), 0)


def _ellipse(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _bins(lab: np.ndarray) -> tuple:
    return (np.clip(lab[..., 0] / 6.25, 0, BINS[0] - 1).astype(int), np.clip((lab[..., 1] + 36) / 3, 0, BINS[1] - 1).astype(int),
            np.clip((lab[..., 2] + 36) / 3, 0, BINS[2] - 1).astype(int))


def _table(pixels: np.ndarray, share: float) -> np.ndarray:
    """Colours that make up at least `share` of these pixels, plus their direct neighbours."""
    count = np.zeros(BINS, np.int64)
    np.add.at(count, _bins(pixels), 1)
    on = np.pad(count >= max(2, share * len(pixels)), 1)
    grown = on.copy()
    for axis in range(3):
        grown |= np.roll(on, 1, axis) | np.roll(on, -1, axis)
    return grown[1:-1, 1:-1, 1:-1]


class ItemFinder:
    def __init__(self, detector=None):
        self.detector = detector
        self.ref_lab = None
        self.person = np.zeros(BINS, bool)      # colours of head and clothes
        self.near = np.zeros((N, N), np.uint8)  # where the person sits; these colours are only removed here
        self.hand = np.zeros(BINS, bool)        # colours of hand and sleeve

    def faces(self, crop) -> list:
        """Faces (x, y, w, h) covering at least 2% of the square, in working pixels."""
        if self.detector is None:
            return []
        found = self.detector.detect(cv2.resize(crop, (N, N), interpolation=cv2.INTER_AREA))[1]
        return [] if found is None else [f[:4] for f in found if f[2] * f[3] >= 0.02 * N * N]

    def learn_scene(self, crops: list[np.ndarray]) -> bool:
        """Returns True if a face was found (then head and clothes colours are known)."""
        self.ref_lab = _lab(np.stack([_small(c) for c in crops]).astype(np.float32).mean(0))
        self.person = np.zeros(BINS, bool)
        self.hand = np.zeros(BINS, bool)
        self.near = np.zeros((N, N), np.uint8)
        faces = self.faces(crops[-1])
        for x, y, w, h in faces:
            head = np.zeros((N, N), np.uint8)
            cv2.ellipse(head, (int(x + w / 2), int(y + 0.42 * h)), (int(0.48 * w), int(0.62 * h)), 0, 0, 360, 1, -1)
            self.person |= _table(self.ref_lab[head > 0], 0.004)
            cv2.ellipse(self.near, (int(x + w / 2), int(y + 0.42 * h)), (int(0.75 * w), int(0.95 * h)), 0, 0, 360, 1, -1)
            self.near[int(min(N, y + h)):, int(max(0, x - w)):int(min(N, x + 2 * w))] = 1
            torso = self.ref_lab[int(min(N, y + 1.6 * h)):, int(max(0, x - 0.2 * w)):int(min(N, x + 1.2 * w))].reshape(-1, 3)
            if len(torso) > 300:
                self.person |= _table(torso, 0.01)
        return bool(faces)

    def _changed(self, lab: np.ndarray) -> np.ndarray:
        shift = np.median((lab - self.ref_lab).reshape(-1, 3), axis=0)      # the camera adapts brightness and colour
        d = lab - self.ref_lab - shift
        changed = ((np.abs(d[..., 0]) > LIGHT) | (np.hypot(d[..., 1], d[..., 2]) > COLOUR)).astype(np.uint8)
        return cv2.morphologyEx(changed, cv2.MORPH_OPEN, _ellipse(5))

    def learn_hand(self, crops: list[np.ndarray]) -> float:
        """Returns the share of the square the hand covered (0 = no hand seen)."""
        pixels, share = [], []
        for c in crops:
            lab = _lab(_small(c))
            m = self._changed(lab)
            share.append(float(m.mean()))
            pixels.append(lab[m > 0])
        pixels = np.concatenate(pixels)
        if np.mean(share) < 0.01:
            return 0.0
        self.hand = _table(pixels, HAND_SHARE)
        return float(np.mean(share))

    def find(self, crop: np.ndarray) -> dict:
        """{'outline', 'cut', 'share', 'changed', 'mask'}; outline and cut are None when no item is found."""
        lab = _lab(_small(crop))
        changed = self._changed(lab)
        b = _bins(lab)
        hand = self.hand[b].astype(np.uint8) & changed
        left = changed & (1 - hand) & (1 - (self.person[b].astype(np.uint8) & self.near))
        left = cv2.morphologyEx(left, cv2.MORPH_OPEN, _ellipse(5))
        left = cv2.morphologyEx(left, cv2.MORPH_CLOSE, _ellipse(13))
        left = cv2.morphologyEx(left, cv2.MORPH_OPEN, _ellipse(9))
        result = {"outline": None, "cut": None, "share": 0.0, "changed": float(changed.mean()), "mask": left}
        count, labels, stats, _ = cv2.connectedComponentsWithStats(left)
        if count < 2:
            return result
        best = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
        if stats[best, cv2.CC_STAT_AREA] < MIN_SHARE * N * N:
            return result
        item = (labels == best).astype(np.uint8)
        if JOIN:                                                            # labels or caps split off by the colour tests
            reach = cv2.dilate(item, _ellipse(2 * JOIN + 1))
            for i in range(1, count):
                if i != best and stats[i, cv2.CC_STAT_AREA] > 0.002 * N * N and reach[labels == i].any():
                    item |= (labels == i).astype(np.uint8)
        parts, _ = cv2.findContours(item, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(np.vstack(parts))
        inside = np.zeros((N, N), np.uint8)
        cv2.drawContours(inside, [hull], -1, 1, -1)
        inside = cv2.dilate(inside, _ellipse(5))
        x, y, w, h = cv2.boundingRect(inside)
        result["share"] = float(inside.mean())
        result["outline"] = (hull * (crop.shape[0] / N)).astype(np.int32)
        solid = cv2.morphologyEx(hand, cv2.MORPH_OPEN, _ellipse(7))         # fingers, not single similar pixels
        result["cut"] = self._cut(crop, inside, cv2.dilate(solid, _ellipse(5)) & inside, (x, y, w, h))
        return result

    @staticmethod
    def _cut(crop, inside, fingers, rect) -> np.ndarray:
        """The item on a white square, fingers painted over, about 256 pixels wide."""
        k = crop.shape[0] / N
        x, y, w, h = (int(v * k) for v in rect)
        size = crop.shape[1], crop.shape[0]
        m = cv2.resize(inside, size, interpolation=cv2.INTER_NEAREST)[y:y + h, x:x + w]
        f = cv2.resize(fingers, size, interpolation=cv2.INTER_NEAREST)[y:y + h, x:x + w]
        item = crop[y:y + h, x:x + w]
        z = min(1.0, 224 / max(item.shape[:2]))
        wh = max(1, int(item.shape[1] * z)), max(1, int(item.shape[0] * z))
        item = cv2.resize(item, wh, interpolation=cv2.INTER_AREA)
        m, f = (cv2.resize(v, wh, interpolation=cv2.INTER_NEAREST) for v in (m, f))
        if 0 < f.sum() < 0.6 * m.sum():
            item = cv2.inpaint(item, f, 3, cv2.INPAINT_TELEA)
        item = np.where(m[..., None] > 0, item, 255).astype(np.uint8)
        s = int(1.15 * max(wh))
        out = np.full((s, s, 3), 255, np.uint8)
        top, left = (s - wh[1]) // 2, (s - wh[0]) // 2
        out[top:top + wh[1], left:left + wh[0]] = item
        return out
