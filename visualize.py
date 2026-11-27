"""
Standalone script to visualize current parking lot state.
Opens a window showing parking-lane.jpg with slot overlays from the database.

Usage: python visualize.py

Green = empty, Red = occupied.
Press any key to close the window.
"""

import cv2
import numpy as np
from db import get_all_slots

PARKING_IMAGE = "parking-lane.jpg"


def visualize():
    img = cv2.imread(PARKING_IMAGE)
    if img is None:
        print(f"Error: Could not load {PARKING_IMAGE}")
        return

    # Resize to fit screen (max 900px wide)
    h, w = img.shape[:2]
    max_w = 900
    scale = 1.0
    if w > max_w:
        scale = max_w / w
        img = cv2.resize(img, (max_w, int(h * scale)))

    slots = get_all_slots()
    # Scale slot coordinates to match resized image
    for slot in slots:
        slot["points"] = [[int(p[0] * scale), int(p[1] * scale)] for p in slot["points"]]
    if not slots:
        print("No slots found in database. Run: python main.py init")
        return

    empty_ids = []
    occupied_ids = []

    for slot in slots:
        pts = np.array(slot["points"], dtype=np.int32)
        is_empty = slot["status"] == "empty"
        color = (0, 255, 0) if is_empty else (0, 0, 255)

        if is_empty:
            empty_ids.append(slot["id"])
        else:
            occupied_ids.append(slot["id"])

        # Transparent fill
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)

        # Border
        cv2.polylines(img, [pts], True, color, 2)

        # Label
        cx = int(np.mean(pts[:, 0]))
        cy = int(np.mean(pts[:, 1]))
        label = f"#{slot['id']}"
        status_text = "EMPTY" if is_empty else "PARKED"
        cv2.putText(img, label, (cx - 15, cy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(img, status_text, (cx - 25, cy + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 2)

    # Summary bar at top
    summary = f"Total: {len(slots)}  |  Empty: {len(empty_ids)}  |  Occupied: {len(occupied_ids)}"
    cv2.rectangle(img, (0, 0), (img.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(img, summary, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Print to terminal too
    print(f"\nParking Lot Status")
    print(f"  Total slots:    {len(slots)}")
    print(f"  Empty:          {len(empty_ids)}  -> {empty_ids}")
    print(f"  Occupied:       {len(occupied_ids)}  -> {occupied_ids}")

    cv2.imshow("Parking Lot - Current Status", img)
    print("\nPress any key on the image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    visualize()
