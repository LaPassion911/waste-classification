"""Find the item a person HOLDS in front of the webcam (used by webcam_client.py).

A ready-made Google MediaPipe model (selfie multiclass segmenter, not trained by this team) labels every pixel as
background, hair, body skin, face skin, clothes or other. It is used only to remove the person from the picture; the
waste class always comes from the team's own classifier.
1. learn(): frames with the hands DOWN give the empty room and the clothes colours. The room is updated later whenever
   no hand is visible.
2. find(): pixels that are neither person nor empty room, and that touch a hand -> the item. Without a hand there is
   no item, so a moving head or body is ignored. It returns the cut-out (item on the room colour) and the item box;
   the client classifies both the cut-out and a square crop of the box and averages the two.
Only the user is followed: the largest face is the user, only hands near it count, and the item must lie near such a
hand, so people moving in the background are ignored.
Limits: an item with the colour of the wall or the clothes behind it can be cut off; the camera must not move.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from item_finder import _bins, _ellipse, _lab, _table

W, H = 320, 240                       # working size (pixels)
BACKGROUND, HAIR, SKIN, FACE, CLOTHES, OTHER = range(6)
LIGHT, COLOUR = 10, 6                 # a pixel differs from the empty room by more than this (lightness, colour)
MIN_ITEM, MIN_HAND = 0.006, 0.006     # smallest item and hand, as a share of the picture
GAP = 14                              # pieces of one item lie at most this far apart (pixels)
ARM = 4.0                             # the user's hand is at most this many face heights from the face
HAND_OF_FACE = 0.12                   # ... and at least this share of the face area
ITEM_OF_HAND = 0.2                    # an item covers at least this share of the visible hand area
ITEM_REACH = 4.0                      # the item lies within this many face heights of the hand
REACH = 13                            # an item lies at most about this far from the hand (pixels)


class Segmenter:
    def __init__(self, model: Path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.net = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_buffer=Path(model).read_bytes()),
            output_category_mask=True, output_confidence_masks=False))

    def __call__(self, frame_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        out = self.net.segment(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        return cv2.resize(np.squeeze(out.category_mask.numpy_view()).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)


def _small(img: np.ndarray) -> np.ndarray:
    return _lab(cv2.GaussianBlur(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), (5, 5), 0))


def _filled(mask: np.ndarray) -> np.ndarray:
    edges, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, edges, -1, 1, -1)
    return out


class HeldItemFinder:
    def __init__(self, segmenter):
        self.segment = segmenter
        self.room = np.zeros((H, W, 3), np.float32)
        self.known = np.zeros((H, W), bool)       # room pixels that were visible at least once
        self.clothes = None
        self.face = None                          # (x, y, w, h) of the user's face, the largest one

    def learn(self, frames: list[np.ndarray]) -> bool:
        """Frames with hands down; slow head movement shows more of the room. False when no person was seen."""
        labs, cats = [_small(f) for f in frames], [self.segment(f) for f in frames]
        stack = np.stack(labs)
        free = np.stack([cv2.dilate((c != BACKGROUND).astype(np.uint8), _ellipse(5)) == 0 for c in cats])
        self.known = free.sum(0) >= max(1, len(frames) // 6)
        masked = np.ma.masked_array(stack, np.repeat(~free[..., None], 3, axis=3))
        self.room = np.ma.median(masked, axis=0).filled(0).astype(np.float32)
        worn = np.concatenate([lab[c == CLOTHES] for lab, c in zip(labs, cats)])
        self.clothes = _table(worn, 0.004) if len(worn) > 300 else None
        return any((c == FACE).mean() > 0.005 for c in cats)

    def _full_room(self) -> np.ndarray:
        """The room with places never seen (behind the person) guessed from the known places around them."""
        weight = self.known.astype(np.float32)
        total = cv2.GaussianBlur(self.room * weight[..., None], (0, 0), 14)
        norm = cv2.GaussianBlur(weight, (0, 0), 14)[..., None]
        average = self.room[self.known].mean(0) if self.known.any() else np.float32([60, 0, 0])
        guess = np.where(norm > 0.01, total / np.maximum(norm, 0.01), average)
        return np.where(self.known[..., None], self.room, guess).astype(np.float32)

    def _update_room(self, cat, lab) -> None:
        """While no hand is visible, keep learning the room: light changes and places the body covered before."""
        free = cv2.dilate((cat != BACKGROUND).astype(np.uint8), _ellipse(7)) == 0
        first = free & ~self.known
        self.room[first] = lab[first]
        old = free & self.known
        self.room[old] = 0.8 * self.room[old] + 0.2 * lab[old]
        self.known |= free

    def _faces(self, cat: np.ndarray) -> list:
        """All faces (x, y, w, h), largest first. The largest is the user (closest to the camera); it is kept while
        the item hides the user's face."""
        n, _, st, _ = cv2.connectedComponentsWithStats((cat == FACE).astype(np.uint8))
        faces = sorted((tuple(int(v) for v in st[i, :4]) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.001 * W * H),
                       key=lambda f: -f[2] * f[3])
        if faces and faces[0][2] * faces[0][3] > 0.01 * W * H:
            self.face = faces[0]
        elif self.face is not None:
            faces.insert(0, self.face)
        return faces

    def _hands(self, cat: np.ndarray) -> np.ndarray:
        """The user's hands: body skin that belongs to the user's face (each hand belongs to the nearest face,
        measured in face heights), big enough, without the neck. Hands of other people are ignored."""
        skin = (cat == SKIN).astype(np.uint8)
        faces = self._faces(cat)
        for x, y, w, h in faces[:1]:
            skin[y + int(0.7 * h):y + int(1.6 * h), max(0, x - w // 10):x + w + w // 10] = 0
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, _ellipse(5))
        n, lab, st, cen = cv2.connectedComponentsWithStats(skin)
        keep = []
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < MIN_HAND * W * H:
                continue
            if faces:
                d = [np.hypot(cen[i][0] - (x + w / 2), cen[i][1] - (y + h / 2)) / h for x, y, w, h in faces]
                x, y, w, h = faces[0]
                if int(np.argmin(d)) != 0 or d[0] > ARM or st[i, cv2.CC_STAT_AREA] < HAND_OF_FACE * w * h:
                    continue
            keep.append(i)
        return np.isin(lab, keep).astype(np.uint8)

    def find(self, frame: np.ndarray) -> dict:
        """{'hand': bool, 'outline', 'cut'}; outline and cut are None when no held item is found."""
        cat, lab = self.segment(frame), _small(frame)
        hand = self._hands(cat)
        result = {"hand": bool(hand.any()), "outline": None, "cut": None, "box": None, "cat": cat}
        if not result["hand"]:
            self._update_room(cat, lab)
            return result
        room = (cat == BACKGROUND) & self.known
        shift = np.median((lab - self.room)[room], axis=0) if room.sum() > 500 else 0     # exposure changes
        d = lab - self._full_room() - shift
        loose = np.where(self.known, 1.0, 2.0)                      # guessed places need a clearer difference
        new = (np.abs(d[..., 0]) > LIGHT * loose) | (np.hypot(d[..., 1], d[..., 2]) > COLOUR * loose)
        item = (cat == OTHER) | ((cat == BACKGROUND) & new)
        if self.clothes is not None:                                # item pixels that the model took for clothes
            item |= (cat == CLOTHES) & ~self.clothes[_bins(lab)]
        item = cv2.morphologyEx(item.astype(np.uint8), cv2.MORPH_OPEN, _ellipse(5))
        item = cv2.morphologyEx(item, cv2.MORPH_CLOSE, _ellipse(9))
        item[(cat == HAIR) | (cat == FACE)] = 0
        if self.face is not None:                                   # only look close to the user's hand
            reach = ITEM_REACH * self.face[3]
            item[cv2.distanceTransform((1 - hand).astype(np.uint8), cv2.DIST_L2, 5) > reach] = 0
        near = cv2.dilate(hand, _ellipse(2 * REACH + 1))
        n, parts, st, _ = cv2.connectedComponentsWithStats(item)
        other = cat == OTHER
        size = [0] + [st[i, cv2.CC_STAT_AREA] + 2 * int(other[parts == i].sum()) if near[parts == i].sum() >= 25 else 0
                      for i in range(1, n)]
        if max(size) == 0:
            return result
        best = int(np.argmax(size))
        held = (parts == best).astype(np.uint8)
        close = cv2.dilate(held, _ellipse(2 * GAP + 1))             # pieces of the same item, e.g. cap and label
        for i in range(1, n):
            area = st[i, cv2.CC_STAT_AREA]
            if i != best and 0.1 * held.sum() < area and (close[parts == i].sum() > 0.3 * area):
                held |= (parts == i).astype(np.uint8)
        if held.mean() < MIN_ITEM or held.sum() < ITEM_OF_HAND * hand.sum():     # a small piece of the room or
            return result                                                     # of someone behind, not an item
        area = self._shape(frame, cat, np.maximum(np.abs(d[..., 0]) / LIGHT, np.hypot(d[..., 1], d[..., 2]) / COLOUR) / loose, held)
        if area.mean() < MIN_ITEM:
            return result
        fingers = cv2.dilate((cat == SKIN).astype(np.uint8), _ellipse(3)) & area
        k = frame.shape[1] / W
        edges, _ = cv2.findContours(area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        result["outline"] = [(e * k).astype(np.int32) for e in edges]
        result["box"] = tuple(int(v * k) for v in cv2.boundingRect(area))          # x, y, w, h in the frame
        wall = np.median(cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)[cat == BACKGROUND], axis=0) \
            if (cat == BACKGROUND).any() else 200
        result["cut"] = self._cut(frame, area, fingers, wall)
        return result

    @staticmethod
    def box_crop(frame: np.ndarray, box, pad: float = 1.15) -> np.ndarray:
        """Square around the item WITH its real background: transparent items (glass) need what is behind them."""
        x, y, w, h = box
        s = max(8, int(pad * max(w, h)))
        cx, cy = x + w // 2, y + h // 2
        big = cv2.copyMakeBorder(frame, s, s, s, s, cv2.BORDER_REPLICATE)
        return big[cy - s // 2 + s:cy - s // 2 + 2 * s, cx - s // 2 + s:cx - s // 2 + 2 * s]

    @staticmethod
    def _shape(frame, cat, score, held) -> np.ndarray:
        """Exact shape of the item: small gaps closed, edges refined with OpenCV GrabCut, no wall and no person."""
        head = (cat == HAIR) | (cat == FACE)
        person = cv2.morphologyEx((head | ((cat == CLOTHES) & (held == 0))).astype(np.uint8), cv2.MORPH_OPEN, _ellipse(5))
        g = 17
        wide = cv2.copyMakeBorder(held, g, g, g, g, cv2.BORDER_CONSTANT)
        rough = _filled(cv2.morphologyEx(wide, cv2.MORPH_CLOSE, _ellipse(g))[g:-g, g:-g])
        rough = cv2.morphologyEx(rough & (1 - person), cv2.MORPH_OPEN, _ellipse(7)) | cv2.morphologyEx(held, cv2.MORPH_OPEN, _ellipse(7))
        marks = np.full((H, W), cv2.GC_BGD, np.uint8)
        marks[cv2.dilate(rough, _ellipse(25)) > 0] = cv2.GC_PR_BGD
        marks[rough > 0] = cv2.GC_PR_FGD
        marks[(head | ((cat == BACKGROUND) & (score < 0.6))) & (rough == 0)] = cv2.GC_BGD
        marks[(cv2.erode(held, _ellipse(7)) > 0) & ((score > 2) | (cat == OTHER))] = cv2.GC_FGD
        if not (marks == cv2.GC_FGD).any() or not (marks == cv2.GC_BGD).any():
            return rough
        small = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        cv2.setRNGSeed(0)
        cv2.grabCut(small, marks, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)
        fine = ((marks == cv2.GC_FGD) | (marks == cv2.GC_PR_FGD)).astype(np.uint8)
        n, parts, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(fine, cv2.MORPH_OPEN, _ellipse(5)))
        if n < 2:
            return rough
        big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.1 * st[1:, cv2.CC_STAT_AREA].max()]
        fine = _filled(cv2.morphologyEx(np.isin(parts, big).astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(5)))
        edges, _ = cv2.findContours(fine, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = np.zeros_like(fine)
        cv2.drawContours(hull, [cv2.convexHull(np.vstack(edges))], -1, 1, -1)
        if fine.sum() > 0.8 * hull.sum():                           # box, sheet, can: repair small dents
            hull[(head | (cat == CLOTHES)) & (fine == 0)] = 0
            return hull | fine
        return fine

    @staticmethod
    def _cut(frame, area, fingers, wall) -> np.ndarray:
        """The item on a plain square in the colour of the room (about 256 pixels), fingers painted over."""
        size = frame.shape[1], frame.shape[0]
        k = frame.shape[1] / W
        x, y, w, h = (int(v * k) for v in cv2.boundingRect(area))
        m = cv2.resize(area * 255, size, interpolation=cv2.INTER_LINEAR)[y:y + h, x:x + w]
        f = cv2.resize(fingers, size, interpolation=cv2.INTER_NEAREST)[y:y + h, x:x + w]
        z = min(1.0, 224 / max(w, h))
        wh = max(1, int(w * z)), max(1, int(h * z))
        item = cv2.resize(frame[y:y + h, x:x + w], wh, interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, wh, interpolation=cv2.INTER_AREA) > 127
        f = cv2.resize(f, wh, interpolation=cv2.INTER_NEAREST)
        if 0 < f.sum() < 0.5 * m.sum():
            item = cv2.inpaint(item, f, 3, cv2.INPAINT_TELEA)
        s = int(1.15 * max(wh))
        out = np.empty((s, s, 3), np.uint8)
        out[:] = wall
        top, left = (s - wh[1]) // 2, (s - wh[0]) // 2
        out[top:top + wh[1], left:left + wh[0]][m] = item[m]
        return out