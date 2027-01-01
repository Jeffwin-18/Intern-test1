import sqlite3
import json

# Read the testing data
with open("testing_data.json", "r", encoding="utf-8") as file:
    events = json.load(file)

# Connect to the camera database
conn = sqlite3.connect("camera_data.db")
cursor = conn.cursor()

# Create the camera events table
cursor.execute("""
CREATE TABLE IF NOT EXISTS raw_camera_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    storage_id TEXT,
    timestamp TEXT,
    camera_id TEXT,
    detected_activity TEXT,
    detection TEXT,
    movement_description TEXT,
    camera_observation TEXT,
    camera_data_json TEXT NOT NULL,
    raw_event_json TEXT NOT NULL,
    received_at TEXT DEFAULT CURRENT_TIMESTAMP
)
""")

inserted = 0
skipped = 0

for event in events:
    camera = event.get("camera_data")

    if not camera:
        continue

    event_id = str(event["event_id"])

    cursor.execute("""
        INSERT OR IGNORE INTO raw_camera_events (
            event_id,
            storage_id,
            timestamp,
            camera_id,
            detected_activity,
            detection,
            movement_description,
            camera_observation,
            camera_data_json,
            raw_event_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        event_id,
        event.get("storage_id"),
        event.get("timestamp"),
        camera.get("camera_id"),
        camera.get("detected_activity"),
        camera.get("detection"),
        camera.get("movement_description"),
        camera.get("camera_observation"),
        json.dumps(camera, ensure_ascii=False),
        json.dumps(event, ensure_ascii=False)
    ))

    if cursor.rowcount == 1:
        inserted += 1
    else:
        skipped += 1

conn.commit()
conn.close()

print("Camera database created successfully!")
print("New camera records inserted:", inserted)
print("Duplicate records skipped:", skipped)