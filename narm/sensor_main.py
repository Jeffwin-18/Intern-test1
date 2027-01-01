import sqlite3
import json

# Read the testing data
with open("testing_data.json", "r", encoding="utf-8") as file:
    events = json.load(file)

# Connect to the sensor database
conn = sqlite3.connect("sensor_data.db")
cursor = conn.cursor()

# Create the sensor events table
cursor.execute("""
CREATE TABLE IF NOT EXISTS raw_sensor_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    storage_id TEXT,
    timestamp TEXT,
    sensor_id TEXT,
    detected_activity TEXT,
    motion_detected INTEGER,
    activity_status TEXT,
    sensor_observation TEXT,
    sensor_data_json TEXT NOT NULL,
    raw_event_json TEXT NOT NULL,
    received_at TEXT DEFAULT CURRENT_TIMESTAMP
)
""")

inserted = 0
skipped = 0

for event in events:
    sensor = event.get("sensor_data")

    if not sensor:
        continue

    event_id = str(event["event_id"])

    cursor.execute("""
        INSERT OR IGNORE INTO raw_sensor_events (
            event_id,
            storage_id,
            timestamp,
            sensor_id,
            detected_activity,
            motion_detected,
            activity_status,
            sensor_observation,
            sensor_data_json,
            raw_event_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        event_id,
        event.get("storage_id"),
        event.get("timestamp"),
        sensor.get("sensor_id"),
        sensor.get("detected_activity"),
        (
            None if sensor.get("motion_detected") is None
            else int(sensor["motion_detected"])
        ),
        sensor.get("activity_status"),
        sensor.get("sensor_observation"),
        json.dumps(sensor, ensure_ascii=False),
        json.dumps(event, ensure_ascii=False)
    ))

    if cursor.rowcount == 1:
        inserted += 1
    else:
        skipped += 1

conn.commit()
conn.close()

print("Sensor database created successfully!")
print("New sensor records inserted:", inserted)
print("Duplicate records skipped:", skipped)