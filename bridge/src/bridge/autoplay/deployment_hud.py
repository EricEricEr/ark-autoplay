"""Evidence from the 448×256 battle HUD and the right-aligned deployment cards."""

import hashlib
from pathlib import Path

import cv2
import numpy as np


def _unit(values):
    values = np.asarray(values, np.float32).ravel()
    return values / max(float(np.linalg.norm(values)), 1e-6)


class Templates:
    def __init__(self, vectors, labels):
        self.vectors = np.asarray(vectors, np.float32)
        self.labels = np.asarray(labels)
        if self.vectors.ndim != 2 or len(self.vectors) != len(self.labels) or not len(self.labels):
            raise ValueError("Incomplete HUD template bank")
        if not np.isfinite(self.vectors).all():
            raise ValueError("Invalid HUD template values")
        self.classes, self.group = np.unique(self.labels, return_inverse=True)

    def match(self, samples, minimum, margin, eligible=None):
        if not len(samples):
            return None
        scores = (self.vectors @ np.stack(samples).T).max(axis=1)
        if eligible is not None:
            scores = np.where(eligible, scores, -1.0)
        per_label = np.full(len(self.classes), -1.0, np.float32)
        np.maximum.at(per_label, self.group, scores)
        i = int(per_label.argmax())
        second = np.max(np.delete(per_label, i), initial=-1.0)
        if per_label[i] < minimum or per_label[i] - second < margin:
            return None
        return self.classes[i].item()


def _ink(crop):
    image = crop.astype(np.float32)
    background = (image[0] + image[-1]) * 0.5
    bright = (image - background).clip(min=0)
    peak = float(bright.max())
    return bright / max(peak, 1.0), peak


def dp_glyphs(gray):
    area = gray[175:190, 420:445]
    ink, peak = _ink(area)
    if peak < 90:
        return []
    mask = ink >= 0.32
    columns = np.flatnonzero(mask.any(axis=0))
    if not len(columns) or columns[0] == 0 or columns[-1] == area.shape[1] - 1:
        return []
    runs = np.split(columns, np.flatnonzero(np.diff(columns) != 1) + 1)
    if len(runs) > 2:
        return []
    result = []
    for run in runs:
        rows = np.flatnonzero(mask[:, run].any(axis=1))
        height = int(rows[-1] - rows[0] + 1)
        if height < 9 or not 2 <= len(run) <= 12:
            return []
        width = max(1, round(16 * len(run) / height))
        if width > 19:
            return []
        glyph = ink[rows[0] : rows[-1] + 1, run[0] : run[-1] + 1]
        normalized = np.zeros((16, 21), np.float32)
        start = (21 - width) // 2
        normalized[:, start : start + width] = cv2.resize(
            glyph, (width, 16), interpolation=cv2.INTER_LINEAR
        )
        result.append(_unit(normalized))
    return result


def slot_sample(gray):
    ink, peak = _ink(gray[194:203, 434:446])
    if peak < 50:
        return None
    # A second digit prints to the right of the entire one-digit field.
    wide = float(ink[1:-1, 6:].max()) > 0.37
    return _unit(ink[1:-1].clip(min=0.08) - 0.08), wide


def card_left(slot):
    return round(447.5 - 41.5 * slot)


def portrait(rgb, left, dx=0, dy=0):
    image = rgb[222 + dy : 250 + dy, left + 6 + dx : left + 35 + dx]
    thumb = cv2.resize(image, (14, 14), interpolation=cv2.INTER_AREA).astype(np.float32)
    return _unit(thumb - thumb.mean(axis=(0, 1), keepdims=True))


def printed_price(gray, left, dx=0):
    # Only the characters. Exclude the class icon, the ornament above and portrait below.
    patch = gray[213:219, left + 21 + dx : left + 32 + dx].astype(np.float32)
    return _unit(patch - patch.mean())


def _cooldown(image):
    red, green, blue = image.astype(np.int16).transpose(2, 0, 1)
    red_ground = (red > 1.65 * green) & (red > 1.45 * blue)
    light = image.min(axis=2) > 160
    return red_ground.mean() > 0.52 and light.mean() > 0.025


class DeploymentHud:
    def __init__(self, spec: dict, root: Path, size):
        if tuple(size) != (448, 256):
            raise ValueError("Uncalibrated HUD resolution")
        path = (root / spec["file"]).resolve()
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError("Deployment HUD bank digest mismatch")
        with np.load(path, allow_pickle=False) as data:
            self.dp = Templates(data["dp"], data["dp_labels"])
            self.slots = Templates(data["slots"], data["slots_labels"])
            self.face = Templates(data["face"], data["face_labels"])
            self.price = Templates(data["price"], data["price_labels"])
            self.slot_wide = data["slot_wide"]
        if len(self.slot_wide) != len(self.slots.labels):
            raise ValueError("Incomplete remaining-slot width calibration")

    def numbers(self, gray):
        digits = [self.dp.match([glyph], 0.885, 0.032) for glyph in dp_glyphs(gray)]
        result = {}
        if (
            digits
            and all(d is not None for d in digits)
            and not (len(digits) == 2 and digits[0] == 0)
        ):
            result["costs"] = int("".join(str(d) for d in digits))
        slot = slot_sample(gray)
        if slot is not None:
            value = self.slots.match([slot[0]], 0.895, 0.028, self.slot_wide == slot[1])
            if value is not None:
                result["deployment_slots"] = value
        return result

    def card(self, rgb, gray, slot, points):
        left = card_left(slot)
        image = rgb[221:251, left + 5 : left + 36]
        face_luma = gray[222:250, left + 6 : left + 35]
        if _cooldown(image) or np.std(face_luma) < 10:
            return None
        face = self.face.match(
            [portrait(rgb, left, dx, dy) for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))],
            0.79,
            0.065,
        )
        if face is None:
            return None
        card = {"name": face, "screen_slot_from_right": slot}
        cost = self.price.match([printed_price(gray, left, dx) for dx in (-1, 0, 1)], 0.882, 0.043)
        if cost is None:
            return card
        card["cost"] = cost
        icon = np.percentile(gray[211:219, left + 7 : left + 20], 85)
        highlights = np.percentile(face_luma, 95)
        price_light = np.percentile(gray[212:219, left + 21 : left + 32], 95)
        if icon >= 143 and highlights >= 157 and price_light >= 130:
            if points is None or cost <= points:
                card["available"] = True
        elif highlights <= 139 and price_light <= 127 and icon <= 144:
            card["available"] = False
        return card

    def read(self, frame):
        rgb = np.asarray(frame.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        values = self.numbers(gray)
        cards = [self.card(rgb, gray, slot, values.get("costs")) for slot in range(1, 11)]
        cards = [c for c in cards if c is not None]
        names = [c["name"] for c in cards]
        values["hand"] = [c for c in cards if names.count(c["name"]) == 1]
        return values
