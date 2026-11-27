"""
Video-based rider capture + automatic helmet checkin for parking.

Processes a video feed (file or camera), detects riders on bikes using YOLO,
waits for a stable detection, captures the frame, then runs the helmet detection
agent to check helmet + read number plate. If all checks pass, the vehicle is
auto-parked in the first available slot.

Usage:
  python video_capture.py <video_path_or_camera_index>
  python video_capture.py 0                  # webcam
  python video_capture.py parking-entry.mp4  # video file
"""

import asyncio
import cv2
import numpy as np
import os
import argparse
from ultralytics import YOLO

from helmet_detection_agent import detect_helmet
from db import get_empty_slots, mark_slot

# COCO class IDs
PERSON_CLASS = 0
BICYCLE_CLASS = 1
MOTORCYCLE_CLASS = 3

# Stability settings
STABILITY_DURATION = 0.5
POSITION_THRESHOLD = 30
OVERLAP_THRESHOLD = 0.3
CONFIDENCE_THRESHOLD = 0.5

CAPTURES_DIR = "captures"


def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def get_combined_box(box1, box2):
    return [
        min(box1[0], box2[0]),
        min(box1[1], box2[1]),
        max(box1[2], box2[2]),
        max(box1[3], box2[3]),
    ]


def box_center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def distance(p1, p2):
    return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def find_rider_on_bike(results, confidence_threshold=CONFIDENCE_THRESHOLD):
    persons = []
    bikes = []

    for box in results[0].boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        if conf < confidence_threshold:
            continue
        xyxy = box.xyxy[0].cpu().numpy().tolist()

        if cls == PERSON_CLASS:
            persons.append(xyxy)
        elif cls in (BICYCLE_CLASS, MOTORCYCLE_CLASS):
            bikes.append(xyxy)

    rider_boxes = []
    for person in persons:
        for bike in bikes:
            iou = calculate_iou(person, bike)
            person_bottom = person[3]
            bike_top = bike[1]
            bike_bottom = bike[3]
            vertical_overlap = person_bottom > bike_top and person[1] < bike_bottom

            if iou > OVERLAP_THRESHOLD or vertical_overlap:
                combined = get_combined_box(person, bike)
                rider_boxes.append(combined)

    return rider_boxes


class StabilityTracker:
    def __init__(self, stability_duration=STABILITY_DURATION, position_threshold=POSITION_THRESHOLD):
        self.stability_duration = stability_duration
        self.position_threshold = position_threshold
        self.last_center = None
        self.stable_since = None
        self.last_capture_time = 0
        self.cooldown = 3.0

    def update(self, box, current_time):
        center = box_center(box)

        if self.last_center is None:
            self.last_center = center
            self.stable_since = current_time
            return False

        movement = distance(center, self.last_center)

        if movement > self.position_threshold:
            self.stable_since = current_time
            self.last_center = center
            return False

        self.last_center = center
        stable_duration = current_time - self.stable_since

        if stable_duration >= self.stability_duration:
            if (current_time - self.last_capture_time) > self.cooldown:
                self.last_capture_time = current_time
                self.stable_since = current_time
                return True

        return False

    def get_progress(self, current_time):
        if self.stable_since is None:
            return 0.0
        elapsed = current_time - self.stable_since
        return min(elapsed / self.stability_duration, 1.0)

    def reset(self):
        self.last_center = None
        self.stable_since = None


def draw_ui(frame, box, progress, is_capturing=False, checkin_status=None):
    x1, y1, x2, y2 = [int(v) for v in box]

    r = int(255 * (1 - progress))
    g = int(255 * progress)
    color = (0, g, r)

    thickness = 3 if progress > 0.8 else 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    corner_len = 20
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, 4)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, 4)
    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, 4)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, 4)
    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, 4)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, 4)
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, 4)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, 4)

    bar_y = y2 + 10
    bar_width = x2 - x1
    bar_height = 8
    cv2.rectangle(frame, (x1, bar_y), (x2, bar_y + bar_height), (50, 50, 50), -1)
    filled_width = int(bar_width * progress)
    if filled_width > 0:
        cv2.rectangle(frame, (x1, bar_y), (x1 + filled_width, bar_y + bar_height), color, -1)

    label = "Rider Detected"
    if progress >= 1.0:
        label = "CAPTURING!"
    elif progress > 0:
        label = f"Hold steady... {int(progress * 100)}%"
    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    if is_capturing:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (255, 255, 255), -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

    # Show checkin result on screen
    if checkin_status:
        status_color = (0, 255, 0) if checkin_status["allowed"] else (0, 0, 255)
        cv2.putText(frame, checkin_status["message"], (10, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

    return frame


def run_checkin(image_path):
    """Run helmet detection + parking checkin on a captured image.

    Returns a dict with 'allowed' (bool) and 'message' (str).
    """
    print(f"\n--- Running helmet checkin on {image_path} ---")
    try:
        result = asyncio.run(detect_helmet(image_path))
    except Exception as e:
        msg = f"Checkin error: {e}"
        print(msg)
        return {"allowed": False, "message": msg}

    print(f"  Bike: {result.bike} | Helmet: {result.helmet} | Plate: {result.vehicle_number}")

    if not result.bike:
        msg = "DENIED: No bike detected"
        print(f"  {msg}")
        return {"allowed": False, "message": msg}
    if not result.helmet:
        msg = "DENIED: No helmet - parking not allowed"
        print(f"  {msg}")
        return {"allowed": False, "message": msg}
    if not result.vehicle_number:
        msg = "DENIED: Number plate not readable"
        print(f"  {msg}")
        return {"allowed": False, "message": msg}

    empty_slots = get_empty_slots()
    if not empty_slots:
        msg = "DENIED: No empty slots available"
        print(f"  {msg}")
        return {"allowed": False, "message": msg}

    slot_id = empty_slots[0]["id"]
    mark_slot(slot_id, "occupied", vehicle_number=result.vehicle_number)
    msg = f"APPROVED: {result.vehicle_number} -> Slot {slot_id}"
    print(f"  {msg}")
    return {"allowed": True, "message": msg}


def process_video(video_path, stability_duration=STABILITY_DURATION,
                   position_threshold=POSITION_THRESHOLD,
                   confidence_threshold=CONFIDENCE_THRESHOLD):
    os.makedirs(CAPTURES_DIR, exist_ok=True)

    print("Loading YOLOv8 model...")
    model = YOLO("yolov8n.pt")

    # Support camera index (e.g. "0") or video file path
    try:
        video_source = int(video_path)
    except ValueError:
        video_source = video_path

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Error: Could not open video source '{video_path}'")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    is_camera = isinstance(video_source, int) or total_frames <= 0

    print(f"Source: {'Camera' if is_camera else video_path}")
    if not is_camera:
        print(f"FPS: {fps}, Total frames: {total_frames}")
    print(f"Stability: {stability_duration}s | Threshold: {position_threshold}px")
    print(f"Captures saved to: {os.path.abspath(CAPTURES_DIR)}/")
    print("Press 'q' to quit\n")

    tracker = StabilityTracker(stability_duration=stability_duration,
                               position_threshold=position_threshold)
    capture_count = 0
    frame_number = 0
    is_capturing = False
    capture_flash_frames = 0
    checkin_status = None
    checkin_display_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            if is_camera:
                continue
            break

        frame_number += 1
        current_time = frame_number / fps

        results = model(frame, verbose=False)
        rider_boxes = find_rider_on_bike(results, confidence_threshold)

        if rider_boxes:
            largest_box = max(rider_boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            should_capture = tracker.update(largest_box, current_time)
            progress = tracker.get_progress(current_time)

            if should_capture:
                capture_count += 1
                filename = f"capture_{capture_count:04d}_frame{frame_number}.jpg"
                filepath = os.path.join(CAPTURES_DIR, filename)
                cv2.imwrite(filepath, frame)
                print(f"[CAPTURED] {filename} at {current_time:.1f}s")
                is_capturing = True
                capture_flash_frames = 5

                # Run helmet checkin on the captured frame
                checkin_status = run_checkin(filepath)
                checkin_display_frames = int(fps * 5)  # show result for 5 seconds

            frame = draw_ui(frame, largest_box, progress, is_capturing,
                          checkin_status if checkin_display_frames > 0 else None)

            if capture_flash_frames > 0:
                capture_flash_frames -= 1
                if capture_flash_frames == 0:
                    is_capturing = False
        else:
            tracker.reset()

        if checkin_display_frames > 0:
            checkin_display_frames -= 1

        if is_camera:
            info = f"Time: {current_time:.1f}s | Captures: {capture_count}"
        else:
            info = f"Frame: {frame_number}/{total_frames} | Time: {current_time:.1f}s | Captures: {capture_count}"
        cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        frame = cv2.resize(frame, (640, 480))
        cv2.imshow("Parking Entry - Rider Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone! Total captures: {capture_count}")


def main():
    parser = argparse.ArgumentParser(
        description="Video-based rider capture + automatic helmet checkin for parking")
    parser.add_argument("video", help="Path to video file or camera index (0 for webcam)")
    parser.add_argument("--stability", type=float, default=STABILITY_DURATION,
                        help=f"Seconds the rider must be stable before capture (default: {STABILITY_DURATION})")
    parser.add_argument("--threshold", type=int, default=POSITION_THRESHOLD,
                        help=f"Max pixel movement to count as stable (default: {POSITION_THRESHOLD})")
    parser.add_argument("--confidence", type=float, default=CONFIDENCE_THRESHOLD,
                        help=f"YOLO detection confidence threshold (default: {CONFIDENCE_THRESHOLD})")
    args = parser.parse_args()

    process_video(args.video, args.stability, args.threshold, args.confidence)


if __name__ == "__main__":
    main()
