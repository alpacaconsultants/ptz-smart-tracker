"""Faces for "Look for" (settings.json lockLookFor): YuNet, OpenCV's small face detector, run through
cv2.FaceDetectorYN. A word of lockLookFor that means a face (FACE_WORDS, the whole word between the commas) is looked
for with it instead of with YOLO-World, which hardly knows the word "face"; every other word stays with YOLO-World
(smart_tracker/controller.py _find puts the two together, smart_tracker/lockon.py Tracks gives the boxes their identities).

The model: models/face_detection_yunet_2023mar.onnx (opencv_zoo, MIT; SHA-256
8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4), in this repository. Missing or not loading: one log
line, no faces, everything else as ever.
"""

from __future__ import annotations

import os
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YUNET_ONNX = os.path.join(HERE, "models", "face_detection_yunet_2023mar.onnx")

_OF = ("", "a ", "the ", "my ", "your ", "his ", "her ", "their ", "human ", "person's ", "a person's ")
FACE_WORDS = {f"{of}{w}" for of in _OF for w in ("face", "faces", "head", "heads")}

# How sure YuNet must be for a box to start a track. Its scores are not on YOLO-World's scale (at lockMinConf's 0.1 it
# finds faces in cupboards), so lockMinConf does not count for faces; as with every other word, half of it keeps a track
# (lockon.py HOLD_K). 0.7 is the limit of OpenCV's own accuracy test of this model. FaceDetectorYN's default, 0.9, is
# for faces turned to the camera, which score over 0.9: most seen from the side score 0.7 to 0.89 and could not start one.
FACE_MIN_SCORE = 0.7
NMS = 0.3        # this and TOP_K: FaceDetectorYN's defaults
TOP_K = 5000
# The picture's longer side is brought down to this for YuNet, never up. 640 is the size of Smart Tracker's own pictures.
# Measured there: a face turned to the camera starts a track from about 20 px high to as high as the picture; 9 ms on an
# M3 Pro (one thread: Ultralytics sets OpenCV to that). At 960 very close faces are found less often, at 320 those under
# 50 px.
MAX_SIDE = 640


def is_face_word(word: str) -> bool:
    return " ".join(word.replace("\u2019", "'").casefold().split()) in FACE_WORDS


def split_words(words: list[str]) -> tuple[str | None, list[str]]:
    """lockLookFor's words -> (the first one that means a face, which every face box is labelled with, or None;
    YOLO-World's words)."""
    return next((w for w in words if is_face_word(w)), None), [w for w in words if not is_face_word(w)]


class Faces:
    """picture -> face boxes. Loads at the first use (a few ms); thread-safe."""

    def __init__(self, log=print, path: str = YUNET_ONNX):
        self.log, self.path = log, path
        self.last_ms = 0.0
        self._net = None
        self._off = False
        self._lock = threading.Lock()

    def detect(self, frame: np.ndarray, label: str = "face") -> list[dict]:
        """-> [{label, conf (YuNet's score), box, cx, cy}], as Detector.detect; [] when the model is not there."""
        with self._lock:
            if self._off:
                return []
            t = time.time()
            h, w = frame.shape[:2]
            k = min(1.0, MAX_SIDE / max(w, h))
            img = frame if k == 1.0 else cv2.resize(frame, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
            size = (img.shape[1], img.shape[0])
            try:
                if self._net is None:
                    if not os.path.isfile(self.path):
                        raise FileNotFoundError(f"{self.path} is missing")
                    self._net = cv2.FaceDetectorYN.create(self.path, "", size, FACE_MIN_SCORE / 2, NMS, TOP_K)
                self._net.setInputSize(size)
                rows = self._net.detect(img)[1]
            except Exception as e:  # noqa: BLE001 - whatever it is: no faces, the other words go on
                self._off, self._net = True, None
                self.log(f"lock-on: faces can't be looked for, the face model did not load or run ({' '.join(str(e).split())})")
                return []
            out = []
            for r in rows if rows is not None else ():
                x1, y1 = max(0.0, float(r[0]) / k), max(0.0, float(r[1]) / k)
                x2, y2 = min(float(w), float(r[0] + r[2]) / k), min(float(h), float(r[1] + r[3]) / k)
                if x2 > x1 and y2 > y1:
                    out.append({"label": label, "conf": round(float(r[14]), 3),
                                "box": (x1, y1, x2, y2), "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2})
            self.last_ms = (time.time() - t) * 1000
            return sorted(out, key=lambda d: -d["conf"])
