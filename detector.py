"""
Parking slot occupancy detector.

Analyzes a parking lot image using pre-configured slot regions (from slots.json)
and determines which slots are empty vs occupied based on edge density analysis.
"""

import cv2
import numpy as np
import json
import os


class ParkingDetector:
    def __init__(self, slots_path="slots.json", threshold=5):
        """
        Args:
            slots_path: Path to the JSON file with slot coordinates.
            threshold: Edge pixel count threshold. Slots with edge pixels
                       below this are considered empty. Adjust based on
                       your camera angle and image resolution.
        """
        self.threshold = threshold
        with open(slots_path) as f:
            data = json.load(f)
        self.slots = data["slots"]

    def _extract_slot_region(self, img, points):
        """Extract the rectangular region for a slot using perspective transform."""
        pts = np.array(points, dtype=np.float32)
        width = int(max(
            np.linalg.norm(pts[0] - pts[1]),
            np.linalg.norm(pts[3] - pts[2])
        ))
        height = int(max(
            np.linalg.norm(pts[0] - pts[3]),
            np.linalg.norm(pts[1] - pts[2])
        ))
        dst = np.array([
            [0, 0], [width, 0], [width, height], [0, height]
        ], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(pts, dst)
        warped = cv2.warpPerspective(img, matrix, (width, height))
        return warped

    def _is_empty(self, slot_img):
        """Determine if a slot region is empty using edge detection."""
        gray = cv2.cvtColor(slot_img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        # Normalize by area so threshold works across different slot sizes
        area = edges.shape[0] * edges.shape[1]
        if area == 0:
            return True
        edge_density = (cv2.countNonZero(edges) / area) * 100
        return edge_density < self.threshold

    def detect(self, image_path):
        """
        Detect empty and occupied slots in the given image.

        Returns:
            dict with keys:
                - empty: list of slot IDs that are empty
                - occupied: list of slot IDs that are occupied
                - total: total number of slots
                - details: list of dicts with id, status, edge_density per slot
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")

        empty = []
        occupied = []
        details = []

        for slot in self.slots:
            slot_img = self._extract_slot_region(img, slot["points"])
            gray = cv2.cvtColor(slot_img, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blur, 50, 150)
            area = edges.shape[0] * edges.shape[1]
            edge_density = (cv2.countNonZero(edges) / area) * 100 if area > 0 else 0

            is_empty = edge_density < self.threshold
            status = "empty" if is_empty else "occupied"

            if is_empty:
                empty.append(slot["id"])
            else:
                occupied.append(slot["id"])

            details.append({
                "id": slot["id"],
                "status": status,
                "edge_density": round(edge_density, 2)
            })

        return {
            "empty": empty,
            "occupied": occupied,
            "total": len(self.slots),
            "details": details
        }

    def annotate(self, image_path, output_path=None):
        """
        Draw detection results on the image.
        Green = empty, Red = occupied.

        Returns the annotated image and detection results.
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")

        result = self.detect(image_path)

        for detail in result["details"]:
            slot = next(s for s in self.slots if s["id"] == detail["id"])
            pts = np.array(slot["points"], dtype=np.int32)
            color = (0, 255, 0) if detail["status"] == "empty" else (0, 0, 255)
            label = f"#{detail['id']} {detail['status']}"

            cv2.polylines(img, [pts], True, color, 2)

            # Fill with transparent overlay
            overlay = img.copy()
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, 0.2, img, 0.8, 0, img)

            cx = int(np.mean(pts[:, 0]))
            cy = int(np.mean(pts[:, 1]))
            cv2.putText(img, label, (cx - 40, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Summary text
        summary = f"Empty: {len(result['empty'])} / {result['total']}"
        cv2.putText(img, summary, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        if output_path:
            cv2.imwrite(output_path, img)

        return img, result
