"""
Generates a synthetic parking lot image with bikes in some slots and empty slots.
Also creates a matching slots.json for testing.
"""

import cv2
import numpy as np
import json

WIDTH, HEIGHT = 1200, 800
SLOT_W, SLOT_H = 120, 200
MARGIN_X, MARGIN_Y = 40, 40
COLS, ROWS = 6, 2
START_X, START_Y = 80, 150

# Which slots have a "bike" (1-indexed slot IDs)
OCCUPIED_SLOTS = {1, 3, 4, 7, 10, 12}


def draw_bike(img, x, y, w, h):
    """Draw a detailed bike/motorcycle shape inside a slot region."""
    cx, cy = x + w // 2, y + h // 2

    # Body / fuel tank (large filled shape)
    body_pts = np.array([
        [cx - 35, cy - 15], [cx + 30, cy - 20],
        [cx + 40, cy + 5], [cx - 30, cy + 10]
    ], dtype=np.int32)
    cv2.fillPoly(img, [body_pts], (30, 30, 180))
    cv2.polylines(img, [body_pts], True, (10, 10, 60), 2)

    # Front wheel
    cv2.circle(img, (cx + 30, cy + 55), 28, (20, 20, 20), -1)
    cv2.circle(img, (cx + 30, cy + 55), 28, (200, 200, 200), 2)
    cv2.circle(img, (cx + 30, cy + 55), 10, (60, 60, 60), -1)
    # Rear wheel
    cv2.circle(img, (cx - 30, cy + 55), 28, (20, 20, 20), -1)
    cv2.circle(img, (cx - 30, cy + 55), 28, (200, 200, 200), 2)
    cv2.circle(img, (cx - 30, cy + 55), 10, (60, 60, 60), -1)

    # Spokes
    for angle in range(0, 360, 30):
        rad = np.radians(angle)
        for wcx in [cx + 30, cx - 30]:
            ex = int(wcx + 24 * np.cos(rad))
            ey = int((cy + 55) + 24 * np.sin(rad))
            cv2.line(img, (wcx, cy + 55), (ex, ey), (150, 150, 150), 1)

    # Frame tubes
    cv2.line(img, (cx - 30, cy + 55), (cx - 10, cy - 10), (180, 180, 180), 3)
    cv2.line(img, (cx + 30, cy + 55), (cx + 10, cy - 15), (180, 180, 180), 3)
    cv2.line(img, (cx - 10, cy - 10), (cx + 10, cy - 15), (180, 180, 180), 3)

    # Handlebar
    cv2.line(img, (cx + 5, cy - 35), (cx + 35, cy - 45), (220, 220, 220), 4)
    cv2.line(img, (cx + 5, cy - 35), (cx - 15, cy - 45), (220, 220, 220), 4)
    cv2.line(img, (cx + 10, cy - 15), (cx + 5, cy - 35), (180, 180, 180), 3)

    # Seat
    cv2.ellipse(img, (cx - 10, cy - 20), (25, 8), -5, 0, 360, (40, 40, 40), -1)
    cv2.ellipse(img, (cx - 10, cy - 20), (25, 8), -5, 0, 360, (200, 200, 200), 2)

    # Exhaust pipe
    cv2.line(img, (cx - 30, cy + 25), (cx - 50, cy + 35), (160, 160, 160), 3)
    cv2.circle(img, (cx - 50, cy + 35), 5, (140, 140, 140), -1)

    # Headlight
    cv2.circle(img, (cx + 38, cy - 25), 6, (0, 255, 255), -1)
    cv2.circle(img, (cx + 38, cy - 25), 8, (200, 200, 200), 2)

    # Mudguards
    cv2.ellipse(img, (cx + 30, cy + 30), (30, 8), 0, 180, 360, (100, 100, 100), 3)
    cv2.ellipse(img, (cx - 30, cy + 30), (30, 8), 0, 180, 360, (100, 100, 100), 3)


def main():
    # Gray asphalt background
    img = np.full((HEIGHT, WIDTH, 3), (90, 90, 90), dtype=np.uint8)

    # Add some texture/noise to simulate asphalt
    noise = np.random.randint(-10, 10, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Title
    cv2.putText(img, "PARKING LOT - BIKE AREA", (300, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

    slots = []
    slot_id = 1

    for row in range(ROWS):
        for col in range(COLS):
            x = START_X + col * (SLOT_W + MARGIN_X)
            y = START_Y + row * (SLOT_H + MARGIN_Y)

            # Draw slot boundary (white lines)
            pts = np.array([
                [x, y], [x + SLOT_W, y],
                [x + SLOT_W, y + SLOT_H], [x, y + SLOT_H]
            ], dtype=np.int32)
            cv2.polylines(img, [pts], True, (200, 200, 200), 2)

            # Slot number painted on ground
            cv2.putText(img, str(slot_id), (x + 5, y + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1)

            # Draw bike if occupied
            if slot_id in OCCUPIED_SLOTS:
                draw_bike(img, x, y, SLOT_W, SLOT_H)

            # Inset detection region by padding to exclude boundary lines
            p = 6
            slots.append({
                "id": slot_id,
                "points": [
                    [x + p, y + p], [x + SLOT_W - p, y + p],
                    [x + SLOT_W - p, y + SLOT_H - p], [x + p, y + SLOT_H - p]
                ]
            })
            slot_id += 1

    # Save image
    cv2.imwrite("sample_parking.jpg", img)
    print("Saved: sample_parking.jpg")

    # Save matching slots config
    with open("slots.json", "w") as f:
        json.dump({"slots": slots}, f, indent=2)
    print("Saved: slots.json")

    # Print expected results
    total = ROWS * COLS
    empty = [i for i in range(1, total + 1) if i not in OCCUPIED_SLOTS]
    print(f"\nTotal slots: {total}")
    print(f"Occupied (bikes): {sorted(OCCUPIED_SLOTS)}")
    print(f"Empty: {empty}")


if __name__ == "__main__":
    main()
