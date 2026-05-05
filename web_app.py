import base64
from datetime import datetime
import math
import time

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

from detector_engine import OUTPUT_DIR, FaceDetector, build_report, write_report_json

app = Flask(__name__)
TRACK_MAX_MISSES = 10
TRACK_MATCH_DISTANCE = 90


class TrackManager:
    def __init__(self):
        self.reset()

    def reset(self):
        self.next_id = 1
        self.tracks = {}
        self.total_unique = 0
        self.frame_index = 0
        self.events = []
        self.session_started_at = datetime.now().isoformat(timespec="seconds")
        self.face_count_history = []
        self.last_latency_ms = 0.0

    @staticmethod
    def _center(box):
        return (box["x"] + box["w"] / 2.0, box["y"] + box["h"] / 2.0)

    @staticmethod
    def _distance(c1, c2):
        return math.hypot(c1[0] - c2[0], c1[1] - c2[1])

    def update(self, boxes):
        self.frame_index += 1
        assigned = set()
        active_ids = list(self.tracks.keys())

        for box in boxes:
            center = self._center(box)
            best_id = None
            best_dist = float("inf")
            for tid in active_ids:
                if tid in assigned:
                    continue
                dist = self._distance(center, self.tracks[tid]["center"])
                if dist < best_dist and dist < TRACK_MATCH_DISTANCE:
                    best_dist = dist
                    best_id = tid

            if best_id is None:
                best_id = self.next_id
                self.next_id += 1
                self.total_unique += 1
                self.events.append(
                    {
                        "type": "enter",
                        "track_id": best_id,
                        "frame": self.frame_index,
                        "time": datetime.now().isoformat(timespec="seconds"),
                    }
                )

            prev = self.tracks.get(best_id)
            if prev:
                # Smooth bbox motion to reduce jitter.
                alpha = 0.65
                box["x"] = int(alpha * prev["x"] + (1 - alpha) * box["x"])
                box["y"] = int(alpha * prev["y"] + (1 - alpha) * box["y"])
                box["w"] = int(alpha * prev["w"] + (1 - alpha) * box["w"])
                box["h"] = int(alpha * prev["h"] + (1 - alpha) * box["h"])
                center = self._center(box)

            box["track_id"] = best_id
            box["misses"] = 0
            box["center"] = center
            self.tracks[best_id] = box
            assigned.add(best_id)

        for tid in list(self.tracks.keys()):
            if tid not in assigned:
                self.tracks[tid]["misses"] += 1
                if self.tracks[tid]["misses"] > TRACK_MAX_MISSES:
                    self.events.append(
                        {
                            "type": "exit",
                            "track_id": tid,
                            "frame": self.frame_index,
                            "time": datetime.now().isoformat(timespec="seconds"),
                        }
                    )
                    del self.tracks[tid]

        visible_tracks = [
            {
                "x": t["x"],
                "y": t["y"],
                "w": t["w"],
                "h": t["h"],
                "confidence": t.get("confidence"),
                "track_id": tid,
            }
            for tid, t in self.tracks.items()
            if t["misses"] == 0
        ]
        self.face_count_history.append(len(visible_tracks))
        if len(self.face_count_history) > 5000:
            self.face_count_history = self.face_count_history[-5000:]
        return visible_tracks

    def summary(self):
        frames = len(self.face_count_history)
        avg_faces = (
            sum(self.face_count_history) / frames if frames > 0 else 0.0
        )
        return {
            "session_started_at": self.session_started_at,
            "frames_processed": self.frame_index,
            "active_tracks": len([t for t in self.tracks.values() if t["misses"] == 0]),
            "total_unique": self.total_unique,
            "max_faces": max(self.face_count_history) if self.face_count_history else 0,
            "avg_faces": round(avg_faces, 3),
            "last_latency_ms": round(self.last_latency_ms, 2),
        }


TRACKER = TrackManager()
DETECTOR_CACHE = {}


def _image_bytes_to_bgr(image_bytes: bytes):
    np_arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image. Please upload a valid image file.")
    return image


def _decode_data_url_to_bgr(data_url: str):
    if "," not in data_url:
        raise ValueError("Invalid frame payload.")
    encoded = data_url.split(",", 1)[1]
    return _image_bytes_to_bgr(base64.b64decode(encoded))


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
    bx1, by1, bx2, by2 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / max(1.0, union)


def _dedupe_boxes(boxes, iou_threshold=0.35):
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b.get("confidence", 1.0), reverse=True)
    kept = []
    for box in boxes:
        if all(_iou(box, existing) < iou_threshold for existing in kept):
            kept.append(box)
    return kept


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/api/detect-frame", methods=["POST"])
def detect_frame():
    payload = request.get_json(silent=True) or {}
    frame_data = payload.get("frame")
    detector_type = payload.get("detector", "haar")
    confidence = float(payload.get("confidence", 0.6))
    save_report = bool(payload.get("save_report", False))

    if not frame_data:
        return jsonify({"error": "Missing frame data."}), 400

    try:
        started = time.perf_counter()
        image_bgr = _decode_data_url_to_bgr(frame_data)
        detector_key = (detector_type, round(confidence, 2))
        detector = DETECTOR_CACHE.get(detector_key)
        if detector is None:
            detector = FaceDetector(
                detector_type=detector_type, confidence_threshold=confidence
            )
            DETECTOR_CACHE[detector_key] = detector
        faces = detector.detect(image_bgr)
        raw_boxes = [
            {
                "x": face.x,
                "y": face.y,
                "w": face.w,
                "h": face.h,
                "confidence": face.confidence,
            }
            for face in faces
        ]
        deduped = _dedupe_boxes(raw_boxes)
        tracked = TRACKER.update(deduped)
        TRACKER.last_latency_ms = (time.perf_counter() - started) * 1000.0

        if save_report:
            report = build_report(
                [len(tracked)], detector_type=detector_type, source="webcam-frame"
            )
            report_path = OUTPUT_DIR / f"web_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            write_report_json(report, report_path)

        return jsonify(
            {
                "count": len(tracked),
                "boxes": tracked,
                "stats": {
                    **TRACKER.summary(),
                    "active_tracks": len(tracked),
                },
                "events": TRACKER.events[-8:],
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/reset-session", methods=["POST"])
def reset_session():
    TRACKER.reset()
    return jsonify({"ok": True, "stats": TRACKER.summary(), "events": []})


@app.route("/api/session-report", methods=["GET"])
def session_report():
    report = {
        "summary": TRACKER.summary(),
        "events": TRACKER.events,
    }
    return jsonify(report)


@app.route("/api/export-session", methods=["POST"])
def export_session():
    payload = request.get_json(silent=True) or {}
    detector_type = payload.get("detector", "haar")
    report = build_report(
        TRACKER.face_count_history, detector_type=detector_type, source="webcam-session"
    )
    report["session"] = TRACKER.summary()
    report["events"] = TRACKER.events
    report_path = OUTPUT_DIR / f"session_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    write_report_json(report, report_path)
    return jsonify({"ok": True, "path": str(report_path), "report": report})


if __name__ == "__main__":
    app.run(debug=True)
