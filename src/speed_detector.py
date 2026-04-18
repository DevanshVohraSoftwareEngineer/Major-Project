"""Traffic speed detection system using YOLOv8 + centroid tracking."""
import argparse
import time
from collections import deque, defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

from tracker import CentroidTracker


VEHICLE_CLASSES = {2: "car", 3: "motorbike", 5: "bus", 7: "truck"}


class SpeedEstimator:
    """Estimates speed using pixel displacement, FPS, and a meters-per-pixel scale."""

    def __init__(self, fps, meters_per_pixel, history=8):
        self.fps = fps
        self.mpp = meters_per_pixel
        self.history = history
        self.positions = defaultdict(lambda: deque(maxlen=history))

    def update(self, oid, centroid):
        self.positions[oid].append(centroid)

    def speed_kmh(self, oid):
        pts = self.positions[oid]
        if len(pts) < 2:
            return 0.0
        dx = pts[-1][0] - pts[0][0]
        dy = pts[-1][1] - pts[0][1]
        pixel_dist = (dx * dx + dy * dy) ** 0.5
        meters = pixel_dist * self.mpp
        seconds = (len(pts) - 1) / self.fps
        if seconds <= 0:
            return 0.0
        return (meters / seconds) * 3.6


def draw_overlay(frame, bbox, oid, speed, limit):
    x1, y1, x2, y2 = bbox
    over = speed > limit
    color = (0, 0, 255) if over else (0, 200, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"ID {oid}  {speed:5.1f} km/h"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, label, (x1 + 3, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if over:
        cv2.putText(frame, "OVER SPEED", (x1, y2 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)


def run(source, model_path, mpp, limit, conf, show, save_path):
    model = YOLO(model_path)

    cap = cv2.VideoCapture(0 if source == "0" else source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    tracker = CentroidTracker(max_disappeared=int(fps), max_distance=max(w, h) // 6)
    estimator = SpeedEstimator(fps=fps, meters_per_pixel=mpp)

    writer = None
    if save_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_path, fourcc, fps, (w, h))

    bbox_by_centroid = {}
    frame_count = 0
    t0 = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_count += 1

        results = model(frame, conf=conf, verbose=False)[0]

        rects = []
        bbox_by_centroid.clear()
        for box in results.boxes:
            cls = int(box.cls[0])
            if cls not in VEHICLE_CLASSES:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            rects.append((x1, y1, x2, y2))
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            bbox_by_centroid[(cx, cy)] = (x1, y1, x2, y2)

        objects = tracker.update(rects)

        log_this_frame = frame_count % 15 == 0
        for oid, centroid in objects.items():
            estimator.update(oid, centroid)
            speed = estimator.speed_kmh(oid)
            if log_this_frame and speed > 0:
                flag = " OVER" if speed > limit else ""
                print(f"[frame {frame_count:4d}] vehicle #{oid:<3d} speed {speed:6.1f} km/h{flag}")
            bbox = bbox_by_centroid.get(tuple(centroid))
            if bbox is None and bbox_by_centroid:
                bbox = min(
                    bbox_by_centroid.values(),
                    key=lambda b: (centroid[0] - (b[0] + b[2]) / 2) ** 2
                                  + (centroid[1] - (b[1] + b[3]) / 2) ** 2,
                )
            if bbox is None:
                continue
            draw_overlay(frame, bbox, oid, speed, limit)

        elapsed = time.time() - t0
        proc_fps = frame_count / elapsed if elapsed > 0 else 0.0
        hud = f"Vehicles: {len(objects)}  Limit: {limit} km/h  FPS: {proc_fps:.1f}"
        cv2.rectangle(frame, (0, 0), (w, 28), (30, 30, 30), -1)
        cv2.putText(frame, hud, (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)

        if writer is not None:
            writer.write(frame)

        if show:
            cv2.imshow("Traffic Speed Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


def parse_args():
    p = argparse.ArgumentParser(description="Traffic speed detection using YOLO.")
    p.add_argument("--source", default="0",
                   help="Video file path or '0' for webcam.")
    p.add_argument("--model", default="yolov8n.pt",
                   help="YOLO model weights (auto-downloaded by ultralytics).")
    p.add_argument("--mpp", type=float, default=0.05,
                   help="Meters per pixel (calibration). Tune for your camera.")
    p.add_argument("--limit", type=float, default=60.0,
                   help="Speed limit in km/h for highlighting violators.")
    p.add_argument("--conf", type=float, default=0.35,
                   help="Detection confidence threshold.")
    p.add_argument("--no-show", action="store_true",
                   help="Disable live preview window.")
    p.add_argument("--save", default=None,
                   help="Optional output video path (.mp4).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        source=args.source,
        model_path=args.model,
        mpp=args.mpp,
        limit=args.limit,
        conf=args.conf,
        show=not args.no_show,
        save_path=args.save,
    )
