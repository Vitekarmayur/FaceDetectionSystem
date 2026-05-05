import json
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np


MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


@dataclass
class FaceBox:
    x: int
    y: int
    w: int
    h: int
    confidence: Optional[float] = None


class FaceDetector:
    def __init__(self, detector_type: str = "haar", confidence_threshold: float = 0.6):
        self.detector_type = detector_type
        self.confidence_threshold = confidence_threshold
        self._haar = None
        self._dnn = None
        self._load()

    def _load(self):
        if self.detector_type == "haar":
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._haar = cv2.CascadeClassifier(cascade_path)
            if self._haar.empty():
                raise RuntimeError(f"Unable to load Haar cascade file: {cascade_path}")
            return

        if self.detector_type == "dnn":
            proto = MODEL_DIR / "deploy.prototxt"
            model = MODEL_DIR / "res10_300x300_ssd_iter_140000_fp16.caffemodel"
            self._ensure_model(
                proto,
                "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
            )
            self._ensure_model(
                model,
                "https://github.com/opencv/opencv_3rdparty/raw/"
                "19512576c112aa2c7b6328cb0e8d589a4a90a26d/"
                "res10_300x300_ssd_iter_140000_fp16.caffemodel",
            )
            self._dnn = cv2.dnn.readNetFromCaffe(str(proto), str(model))
            return

        raise ValueError("detector_type must be one of: haar, dnn")

    @staticmethod
    def _ensure_model(path: Path, url: str):
        if path.exists():
            return
        urllib.request.urlretrieve(url, path)

    def detect(self, frame) -> List[FaceBox]:
        if self.detector_type == "haar":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._haar.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            return [FaceBox(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]

        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0),
        )
        self._dnn.setInput(blob)
        detections = self._dnn.forward()
        boxes: List[FaceBox] = []
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf < self.confidence_threshold:
                continue
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype("int")
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w - 1, x2)
            y2 = min(h - 1, y2)
            bw = max(0, x2 - x1)
            bh = max(0, y2 - y1)
            if bw > 0 and bh > 0:
                boxes.append(FaceBox(x1, y1, bw, bh, conf))
        return boxes


def draw_faces(frame, faces: List[FaceBox]):
    for face in faces:
        cv2.rectangle(
            frame,
            (face.x, face.y),
            (face.x + face.w, face.y + face.h),
            (0, 255, 0),
            2,
        )
        if face.confidence is not None:
            cv2.putText(
                frame,
                f"{face.confidence:.2f}",
                (face.x, max(20, face.y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
    return frame


def build_report(face_counts: List[int], detector_type: str, source: str):
    elapsed = max(1e-9, float(len(face_counts)))
    return {
        "source": source,
        "detector": detector_type,
        "frames": len(face_counts),
        "max_faces": max(face_counts) if face_counts else 0,
        "avg_faces": (sum(face_counts) / elapsed) if face_counts else 0.0,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def write_report_json(report: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
