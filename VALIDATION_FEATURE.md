# Parking Validation Feature

## Summary
Added duplicate vehicle number plate validation to prevent the same vehicle from being parked in multiple slots simultaneously.

## Changes Made

### 1. Database Function (db.py)
Added `check_vehicle_already_parked(vehicle_number)` function:
- Queries the `slots` table for any occupied slot with the given vehicle number
- Returns `{"parked": True, "slot_id": <lot_number>}` if vehicle is already parked
- Returns `{"parked": False, "slot_id": None}` if vehicle is not currently parked

### 2. Parking Endpoint (app.py - /slots/<id>/park)
Updated to validate vehicle before parking:
1. Receives `vehicle_number` in request JSON
2. Calls `check_vehicle_already_parked()` to validate
3. If vehicle already parked:
   - Returns HTTP 409 (Conflict)
   - Includes error message with current lot number
   - Response includes: `already_allocated`, `lot_number`, and friendly message
4. If vehicle not parked:
   - Proceeds with normal parking validation
   - Parks vehicle in requested slot

### 3. Auto-Checkin Endpoint (app.py - /checkin)
Updated to validate vehicle before auto-parking:
- Same validation applied before parking a vehicle detected from helmet/plate check
- Returns 409 if vehicle already allocated
- Includes lot number in response

## Response Examples

### Vehicle Already Parked (409)
```json
{
  "error": "Vehicle ABC123 is already parked",
  "already_allocated": true,
  "lot_number": 5,
  "message": "Vehicle with number ABC123 is already allocated to parking lot 5"
}
```

### Vehicle Successfully Parked (200)
```json
{
  "message": "ABC123 Parked Successfully at Slot 3",
  "slot_id": 3,
  "vehicle_number": "ABC123",
  "status": "occupied"
}
```

## Usage

### Manual Parking
```bash
curl -X POST http://localhost:5000/slots/3/park \
  -H "Content-Type: application/json" \
  -d '{"vehicle_number": "ABC123"}'
```

### Auto-Checkin (with helmet & plate detection)
```bash
curl -X POST http://localhost:5000/checkin \
  -F "image=@bike.jpg"
```

## Testing

Run the validation function directly:
```python
from db import check_vehicle_already_parked

# Returns {"parked": False, "slot_id": None} if not parked
result = check_vehicle_already_parked("ABC123")
```
