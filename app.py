"""
Flask API for parking slot management.

Reference image: parking-lane.jpg (fixed, single parking lot)

Endpoints:
  GET  /                     - Health check
  GET  /slots                - Get all slots with status
  GET  /slots/empty          - Get only empty slots
  POST /slots/<id>/park      - Mark a slot as occupied (parked), requires vehicle_number
  POST /slots/<id>/free      - Mark a slot as empty (freed), logs exit time
  GET  /slots/<id>           - Get a single slot's status
  GET  /visualize            - Get annotated image of current parking state
  GET  /logs                 - View all parking logs (entry/exit history)
  GET  /logs/active          - View currently parked vehicles
"""

import asyncio
import os
import tempfile

import cv2
import numpy as np
from flask import Flask, request, jsonify, send_file, render_template

from db import get_all_slots, get_empty_slots, get_occupied_slots, mark_slot, get_slot, get_parking_logs, get_active_parking, check_vehicle_already_parked

app = Flask(__name__)

PARKING_IMAGE = "parking-lane.jpg"


@app.route("/")
def index():
    return jsonify({"status": "ok", "message": "Parking Slot Detection API"})


@app.route("/admin")
def admin():
    return render_template("admin.html")


@app.route("/slots")
def all_slots():
    slots = get_all_slots()
    empty = [s for s in slots if s["status"] == "empty"]
    occupied = [s for s in slots if s["status"] == "occupied"]
    return jsonify({
        "total": len(slots),
        "empty_count": len(empty),
        "occupied_count": len(occupied),
        "slots": slots
    })


@app.route("/slots/empty")
def empty_slots():
    slots = get_empty_slots()
    return jsonify({
        "count": len(slots),
        "first_available": slots[0]["id"] if slots else None,
        "empty_slots": [s["id"] for s in slots]
    })


@app.route("/slots/<int:slot_id>")
def slot_detail(slot_id):
    slot = get_slot(slot_id)
    if slot is None:
        return jsonify({"error": f"Slot {slot_id} not found"}), 404
    return jsonify(slot)


@app.route("/slots/<int:slot_id>/park", methods=["POST"])
def park(slot_id):
    data = request.get_json(silent=True) or {}
    vehicle_number = data.get("vehicle_number")
    if not vehicle_number:
        return jsonify({"error": "vehicle_number is required"}), 400

    # Validate: check if vehicle is already parked elsewhere
    vehicle_check = check_vehicle_already_parked(vehicle_number)
    if vehicle_check["parked"]:
        return jsonify({
            "error": f"Vehicle {vehicle_number} is already parked",
            "already_allocated": True,
            "lot_number": vehicle_check["slot_id"],
            "message": f"Vehicle with number {vehicle_number} is already allocated to parking lot {vehicle_check['slot_id']}"
        }), 409

    slot = get_slot(slot_id)
    if slot is None:
        return jsonify({"error": f"Slot {slot_id} not found"}), 404
    if slot["status"] == "occupied":
        return jsonify({"error": f"Slot {slot_id} is already occupied by {slot['vehicle_number']}"}), 409
    mark_slot(slot_id, "occupied", vehicle_number=vehicle_number)
    print(f"{vehicle_number} Parked Successfully at Slot {slot_id}")
    return jsonify({
        "message": f"{vehicle_number} Parked Successfully at Slot {slot_id}",
        "slot_id": slot_id,
        "vehicle_number": vehicle_number,
        "status": "occupied"
    })


@app.route("/slots/<int:slot_id>/free", methods=["POST"])
def free(slot_id):
    slot = get_slot(slot_id)
    if slot is None:
        return jsonify({"error": f"Slot {slot_id} not found"}), 404
    if slot["status"] == "empty":
        return jsonify({"error": f"Slot {slot_id} is already empty"}), 409
    vehicle_number = slot["vehicle_number"]
    mark_slot(slot_id, "empty")
    print(f"{vehicle_number} exited from Slot {slot_id}")
    return jsonify({
        "message": f"{vehicle_number} exited from Slot {slot_id}",
        "slot_id": slot_id,
        "vehicle_number": vehicle_number,
        "status": "empty"
    })


@app.route("/logs")
def logs():
    entries = get_parking_logs()
    return jsonify({"count": len(entries), "logs": entries})


@app.route("/logs/active")
def active_logs():
    entries = get_active_parking()
    return jsonify({"count": len(entries), "active": entries})


@app.route("/visualize")
def visualize():
    if not os.path.exists(PARKING_IMAGE):
        return jsonify({"error": f"{PARKING_IMAGE} not found"}), 500

    img = cv2.imread(PARKING_IMAGE)
    slots = get_all_slots()

    for slot in slots:
        pts = np.array(slot["points"], dtype=np.int32)
        is_empty = slot["status"] == "empty"
        color = (0, 255, 0) if is_empty else (0, 0, 255)
        label = f"#{slot['id']} {'empty' if is_empty else 'occupied'}"

        cv2.polylines(img, [pts], True, color, 2)
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, 0.2, img, 0.8, 0, img)

        cx = int(np.mean(pts[:, 0]))
        cy = int(np.mean(pts[:, 1]))
        cv2.putText(img, label, (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    empty_count = sum(1 for s in slots if s["status"] == "empty")
    summary = f"Empty: {empty_count} / {len(slots)}"
    cv2.putText(img, summary, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    cv2.imwrite(tmp.name, img)
    return send_file(tmp.name, mimetype="image/jpeg")


@app.route("/checkin", methods=["POST"])
def checkin():
    """Analyze uploaded bike image: check helmet + read plate + auto-park."""
    if "image" not in request.files:
        return jsonify({"error": "image file is required (multipart field 'image')"}), 400

    uploaded = request.files["image"]
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    uploaded.save(tmp.name)

    try:
        from helmet_detection_agent import detect_helmet
        result = asyncio.run(detect_helmet(tmp.name))
    finally:
        os.unlink(tmp.name)

    detection = {
        "bike": result.bike,
        "helmet": result.helmet,
        "vehicle_number": result.vehicle_number,
    }

    if not result.bike:
        return jsonify({"allowed": False, "reason": "No bike/motorcycle detected", "detection": detection}), 400
    if not result.helmet:
        return jsonify({"allowed": False, "reason": "Rider is not wearing a helmet", "detection": detection}), 403
    if not result.vehicle_number:
        return jsonify({"allowed": False, "reason": "Vehicle number plate could not be read", "detection": detection}), 400

    # Validate: check if vehicle is already parked
    vehicle_check = check_vehicle_already_parked(result.vehicle_number)
    if vehicle_check["parked"]:
        return jsonify({
            "allowed": False,
            "reason": f"Vehicle is already parked",
            "already_allocated": True,
            "lot_number": vehicle_check["slot_id"],
            "message": f"Vehicle {result.vehicle_number} is already allocated to parking lot {vehicle_check['slot_id']}",
            "detection": detection
        }), 409

    empty = get_empty_slots()
    if not empty:
        return jsonify({"allowed": False, "reason": "No empty parking slots available", "detection": detection}), 409

    slot_id = empty[0]["id"]
    mark_slot(slot_id, "occupied", vehicle_number=result.vehicle_number)
    return jsonify({
        "allowed": True,
        "message": f"{result.vehicle_number} parked successfully at Slot {slot_id}",
        "slot_id": slot_id,
        "vehicle_number": result.vehicle_number,
        "detection": detection,
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
