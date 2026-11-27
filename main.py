"""
CLI entry point for parking slot detection.

Usage:
  python main.py configure               - Mark slots on parking-lane.jpg interactively
  python main.py init                     - Initialize database from slots.json
  python main.py detect                   - Detect empty/occupied via image analysis
  python main.py status                   - Show current slot status from database
  python main.py park <slot_id> <vehicle>  - Mark a slot as occupied with vehicle number
  python main.py free <slot_id>           - Mark a slot as empty (logs exit time)
  python main.py logs                     - View all parking logs
  python main.py visualize                - Open visual display of parking lot
  python main.py serve                    - Start the Flask API server
  python main.py checkin <image_path>     - Helmet check + auto-park via image analysis
  python main.py watch <video_or_camera>  - Live video feed: detect rider -> capture -> helmet check -> auto-park
"""

import asyncio
import sys
import json
from pathlib import Path

PARKING_IMAGE = "parking-lane.jpg"


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    command = sys.argv[1]

    if command == "configure":
        import os
        os.execvp(sys.executable, [sys.executable, "configure_slots.py", PARKING_IMAGE])

    elif command == "init":
        from db import init_db
        init_db()

    elif command == "detect":
        from detector import ParkingDetector
        from db import mark_slot
        detector = ParkingDetector()
        result = detector.detect(PARKING_IMAGE)
        for detail in result["details"]:
            mark_slot(detail["id"], detail["status"])
        print(json.dumps(result, indent=2))
        print(f"\nEmpty slots: {result['empty']}")
        print(f"Occupied slots: {result['occupied']}")
        print("Database updated.")

    elif command == "status":
        from db import get_all_slots
        slots = get_all_slots()
        empty = [s["id"] for s in slots if s["status"] == "empty"]
        occupied = [s["id"] for s in slots if s["status"] == "occupied"]
        print(f"Total: {len(slots)}")
        print(f"Empty ({len(empty)}): {empty}")
        print(f"Occupied ({len(occupied)}): {occupied}")

    elif command == "park":
        if len(sys.argv) < 4:
            print("Usage: python main.py park <slot_id> <vehicle_number>")
            sys.exit(1)
        from db import mark_slot, get_slot
        slot_id = int(sys.argv[2])
        vehicle_number = sys.argv[3]
        slot = get_slot(slot_id)
        if slot is None:
            print(f"Slot {slot_id} not found")
            sys.exit(1)
        if slot["status"] == "occupied":
            print(f"Slot {slot_id} is already occupied by {slot['vehicle_number']}")
            sys.exit(1)
        mark_slot(slot_id, "occupied", vehicle_number=vehicle_number)
        print(f"{vehicle_number} Parked Successfully at Slot {slot_id}")

    elif command == "free":
        if len(sys.argv) < 3:
            print("Usage: python main.py free <slot_id>")
            sys.exit(1)
        from db import mark_slot, get_slot
        slot_id = int(sys.argv[2])
        slot = get_slot(slot_id)
        if slot is None:
            print(f"Slot {slot_id} not found")
            sys.exit(1)
        if slot["status"] == "empty":
            print(f"Slot {slot_id} is already empty")
            sys.exit(1)
        vehicle_number = slot["vehicle_number"]
        mark_slot(slot_id, "empty")
        print(f"{vehicle_number} exited from Slot {slot_id}")

    elif command == "logs":
        from db import get_parking_logs
        logs = get_parking_logs()
        if not logs:
            print("No parking logs yet.")
        else:
            print(f"{'ID':<5} {'Slot':<6} {'Vehicle':<15} {'Entry Time':<22} {'Exit Time':<22}")
            print("-" * 70)
            for log in logs:
                exit_time = log["exit_time"] or "-- still parked --"
                print(f"{log['id']:<5} {log['slot_id']:<6} {log['vehicle_number']:<15} {log['entry_time']:<22} {exit_time:<22}")

    elif command == "visualize":
        import os
        os.execvp(sys.executable, [sys.executable, "visualize.py"])

    elif command == "checkin":
        if len(sys.argv) < 3:
            print("Usage: python main.py checkin <image_path>")
            sys.exit(1)
        image_path = sys.argv[2]
        if not Path(image_path).exists():
            print(f"Error: File not found: {image_path}")
            sys.exit(1)

        from helmet_detection_agent import detect_helmet
        from db import get_empty_slots, mark_slot

        print(f"Analyzing image: {image_path}")
        result = asyncio.run(detect_helmet(image_path))
        print(f"Bike detected: {result.bike}")
        print(f"Helmet detected: {result.helmet}")
        print(f"Vehicle number: {result.vehicle_number}")
        print()

        if not result.bike:
            print("DENIED: No bike/motorcycle detected in the image.")
            sys.exit(1)
        if not result.helmet:
            print("DENIED: Rider is not wearing a helmet. Parking not allowed.")
            sys.exit(1)
        if not result.vehicle_number:
            print("DENIED: Vehicle number plate could not be read. Parking not allowed.")
            sys.exit(1)

        empty_slots = get_empty_slots()
        if not empty_slots:
            print("DENIED: No empty parking slots available.")
            sys.exit(1)

        slot_id = empty_slots[0]["id"]
        mark_slot(slot_id, "occupied", vehicle_number=result.vehicle_number)
        print(f"APPROVED: {result.vehicle_number} parked successfully at Slot {slot_id}")

    elif command == "watch":
        if len(sys.argv) < 3:
            print("Usage: python main.py watch <video_path_or_camera_index>")
            sys.exit(1)
        import os
        os.execvp(sys.executable, [sys.executable, "video_capture.py", sys.argv[2]])

    elif command == "serve":
        import os
        os.execvp(sys.executable, [sys.executable, "app.py"])

    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
