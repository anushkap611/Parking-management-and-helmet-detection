"""
SQLite database for parking slot state and parking logs.
Stores each slot's status and vehicle info, plus entry/exit history.
"""

import sqlite3
import json
from datetime import datetime

DB_PATH = "parking.db"
SLOTS_FILE = "slots.json"


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize the database from slots.json. Resets all slots to empty."""
    with open(SLOTS_FILE) as f:
        data = json.load(f)

    conn = get_conn()
    conn.execute("DROP TABLE IF EXISTS slots")
    conn.execute("DROP TABLE IF EXISTS parking_log")
    conn.execute("""
        CREATE TABLE slots (
            id INTEGER PRIMARY KEY,
            status TEXT NOT NULL DEFAULT 'empty',
            vehicle_number TEXT,
            points TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE parking_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            slot_id INTEGER NOT NULL,
            vehicle_number TEXT NOT NULL,
            entry_time TEXT NOT NULL,
            exit_time TEXT,
            FOREIGN KEY (slot_id) REFERENCES slots(id)
        )
    """)
    conn.execute("DELETE FROM slots")
    for slot in data["slots"]:
        conn.execute(
            "INSERT INTO slots (id, status, vehicle_number, points) VALUES (?, ?, ?, ?)",
            (slot["id"], "empty", None, json.dumps(slot["points"]))
        )
    conn.commit()
    conn.close()
    print(f"Initialized {len(data['slots'])} slots in {DB_PATH}")


def get_all_slots():
    conn = get_conn()
    rows = conn.execute("SELECT id, status, vehicle_number, points FROM slots ORDER BY id").fetchall()
    conn.close()
    return [{
        "id": r["id"],
        "status": r["status"],
        "vehicle_number": r["vehicle_number"],
        "points": json.loads(r["points"])
    } for r in rows]


def get_empty_slots():
    conn = get_conn()
    rows = conn.execute("SELECT id, points FROM slots WHERE status = 'empty' ORDER BY id").fetchall()
    conn.close()
    return [{"id": r["id"], "points": json.loads(r["points"])} for r in rows]


def get_occupied_slots():
    conn = get_conn()
    rows = conn.execute("SELECT id, vehicle_number, points FROM slots WHERE status = 'occupied' ORDER BY id").fetchall()
    conn.close()
    return [{"id": r["id"], "vehicle_number": r["vehicle_number"], "points": json.loads(r["points"])} for r in rows]


def mark_slot(slot_id, status, vehicle_number=None):
    """Mark a slot as 'occupied' or 'empty'. Logs entry/exit times."""
    if status not in ("empty", "occupied"):
        raise ValueError("Status must be 'empty' or 'occupied'")

    conn = get_conn()
    now = datetime.now().isoformat()

    if status == "occupied" and vehicle_number:
        conn.execute(
            "UPDATE slots SET status = ?, vehicle_number = ? WHERE id = ?",
            ("occupied", vehicle_number, slot_id)
        )
        conn.execute(
            "INSERT INTO parking_log (slot_id, vehicle_number, entry_time) VALUES (?, ?, ?)",
            (slot_id, vehicle_number, now)
        )
    elif status == "empty":
        # Get current vehicle to close the log entry
        row = conn.execute("SELECT vehicle_number FROM slots WHERE id = ?", (slot_id,)).fetchone()
        if row and row["vehicle_number"]:
            conn.execute(
                "UPDATE parking_log SET exit_time = ? WHERE slot_id = ? AND vehicle_number = ? AND exit_time IS NULL",
                (now, slot_id, row["vehicle_number"])
            )
        conn.execute(
            "UPDATE slots SET status = 'empty', vehicle_number = NULL WHERE id = ?",
            (slot_id,)
        )

    conn.commit()
    conn.close()
    return True


def get_slot(slot_id):
    conn = get_conn()
    row = conn.execute("SELECT id, status, vehicle_number, points FROM slots WHERE id = ?", (slot_id,)).fetchone()
    conn.close()
    if row is None:
        return None
    return {
        "id": row["id"],
        "status": row["status"],
        "vehicle_number": row["vehicle_number"],
        "points": json.loads(row["points"])
    }


def get_parking_logs():
    conn = get_conn()
    rows = conn.execute(
        "SELECT id, slot_id, vehicle_number, entry_time, exit_time FROM parking_log ORDER BY id DESC"
    ).fetchall()
    conn.close()
    return [{
        "id": r["id"],
        "slot_id": r["slot_id"],
        "vehicle_number": r["vehicle_number"],
        "entry_time": r["entry_time"],
        "exit_time": r["exit_time"]
    } for r in rows]


def get_active_parking():
    """Get currently parked vehicles (no exit time yet)."""
    conn = get_conn()
    rows = conn.execute(
        "SELECT id, slot_id, vehicle_number, entry_time FROM parking_log WHERE exit_time IS NULL ORDER BY entry_time"
    ).fetchall()
    conn.close()
    return [{
        "id": r["id"],
        "slot_id": r["slot_id"],
        "vehicle_number": r["vehicle_number"],
        "entry_time": r["entry_time"]
    } for r in rows]


def check_vehicle_already_parked(vehicle_number):
    """
    Check if a vehicle with the given number plate is already parked.

    Returns:
        dict with 'parked' (bool) and 'slot_id' (int or None) keys
    """
    conn = get_conn()
    row = conn.execute(
        "SELECT id FROM slots WHERE vehicle_number = ? AND status = 'occupied'",
        (vehicle_number,)
    ).fetchone()
    conn.close()

    if row:
        return {"parked": True, "slot_id": row["id"]}
    return {"parked": False, "slot_id": None}
