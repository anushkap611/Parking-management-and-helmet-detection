"""
Interactive tool to define parking slot regions on a reference image.
Usage: python configure_slots.py <image_path>

Instructions:
  - Click 4 corners of each parking slot (in order: top-left, top-right, bottom-right, bottom-left)
  - After 4 clicks, the slot is saved and drawn on the image
  - Press 'u' to undo the last saved slot
  - Press 'r' to reset all points for the current (incomplete) slot
  - Press 's' to save the configuration to slots.json and quit
  - Press 'q' to quit without saving
"""

import cv2
import json
import sys
import os

slots = []
current_points = []
img = None
display = None
slot_counter = 1


def redraw():
    global display
    display = img.copy()
    for i, slot in enumerate(slots):
        pts = slot["points"]
        for j in range(4):
            cv2.line(display, tuple(pts[j]), tuple(pts[(j + 1) % 4]), (0, 255, 0), 2)
        cx = sum(p[0] for p in pts) // 4
        cy = sum(p[1] for p in pts) // 4
        cv2.putText(display, str(slot["id"]), (cx - 10, cy + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    for pt in current_points:
        cv2.circle(display, tuple(pt), 5, (0, 0, 255), -1)
    if len(current_points) > 1:
        for j in range(len(current_points) - 1):
            cv2.line(display, tuple(current_points[j]), tuple(current_points[j + 1]), (0, 0, 255), 1)


def on_mouse(event, x, y, flags, param):
    global current_points, slot_counter
    if event == cv2.EVENT_LBUTTONDOWN:
        current_points.append([x, y])
        if len(current_points) == 4:
            slots.append({"id": slot_counter, "points": list(current_points)})
            print(f"Slot {slot_counter} saved: {current_points}")
            slot_counter += 1
            current_points = []
        redraw()


def main():
    global img, display
    if len(sys.argv) < 2:
        print("Usage: python configure_slots.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        sys.exit(1)

    img = cv2.imread(image_path)
    if img is None:
        print(f"Failed to load image: {image_path}")
        sys.exit(1)

    # Resize window to fit screen (max 900px wide)
    h, w = img.shape[:2]
    max_w = 900
    if w > max_w:
        scale = max_w / w
        img = cv2.resize(img, (max_w, int(h * scale)))

    display = img.copy()
    cv2.namedWindow("Configure Parking Slots", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("Configure Parking Slots", on_mouse)

    print("Click 4 corners per slot. Press 's' to save, 'u' to undo, 'r' to reset current, 'q' to quit.")

    while True:
        cv2.imshow("Configure Parking Slots", display)
        key = cv2.waitKey(30) & 0xFF

        if key == ord('s'):
            output_path = os.path.join(os.path.dirname(image_path) or ".", "slots.json")
            with open(output_path, 'w') as f:
                json.dump({"slots": slots}, f, indent=2)
            print(f"Saved {len(slots)} slots to {output_path}")
            break
        elif key == ord('u'):
            if slots:
                removed = slots.pop()
                print(f"Undid slot {removed['id']}")
                redraw()
        elif key == ord('r'):
            current_points = []
            redraw()
            print("Reset current points")
        elif key == ord('q'):
            print("Quit without saving.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
