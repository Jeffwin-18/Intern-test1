import json
import sqlite3
from pathlib import Path
from datetime import datetime



# FILE PATHS


BASE_DIR = Path(__file__).resolve().parent

JSON_FILE = BASE_DIR / "access_reader_data.json"
DB_FILE = BASE_DIR / "access_reader.db"



# VALIDATION SETTINGS


VALID_STATUSES = {"Authorized", "Unauthorized", "Unknown"}

REQUIRED_FIELDS = [
    "access_reader_event_id",
    "incident_id",
    "storage_unit_id",
    "access_reader_id",
    "access_attempted",
    "authorisation_status",
    "access_timestamp"
]



#  READ JSON DATA


def load_json():

    if not JSON_FILE.exists():
        raise FileNotFoundError(
            f"JSON file not found: {JSON_FILE}"
        )

    with open(JSON_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("JSON must contain a list of records.")

    return data



# VALIDATE JSON DATA


def validate_data(data):

    if len(data) != 20:
        raise ValueError(
            f"Expected 20 records, but found {len(data)}."
        )

    event_ids = set()

    for index, record in enumerate(data, start=1):

        # Check required fields
        for field in REQUIRED_FIELDS:
            if field not in record:
                raise ValueError(
                    f"Record {index}: Missing field '{field}'."
                )

        # Check mandatory values
        for field in [
            "access_reader_event_id",
            "incident_id",
            "storage_unit_id",
            "access_reader_id",
            "authorisation_status",
            "access_timestamp"
        ]:
            if record[field] is None or str(record[field]).strip() == "":
                raise ValueError(
                    f"Record {index}: '{field}' cannot be empty."
                )

        # Check unique Access Reader Event ID
        event_id = record["access_reader_event_id"]

        if event_id in event_ids:
            raise ValueError(
                f"Duplicate Access Reader Event ID: {event_id}"
            )

        event_ids.add(event_id)

        # Check access_attempted
        attempted = record["access_attempted"]

        if attempted not in (0, 1, None):
            raise ValueError(
                f"Invalid access_attempted value in {event_id}."
            )

        # Check authorization status
        status = record["authorisation_status"]

        if status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid authorization status in {event_id}."
            )

        # No attempt or unknown attempt cannot be marked Authorized/Unauthorized
        if attempted in (0, None) and status != "Unknown":
            raise ValueError(
                f"Inconsistent access data in {event_id}: "
                "access_attempted is 0 or NULL, so status must be Unknown."
            )

        # Check timestamp
        try:
            datetime.fromisoformat(record["access_timestamp"])
        except (ValueError, TypeError):
            raise ValueError(
                f"Invalid access_timestamp in {event_id}."
            )

    print("JSON validation successful.")
    print(f"Total records validated: {len(data)}")



#  CREATE SQLITE DATABASE


def create_database(data):

    if DB_FILE.exists():
        raise FileExistsError(
            f"{DB_FILE.name} already exists. "
            "Rename or back up the existing database before running this script."
        )

    connection = sqlite3.connect(DB_FILE)
    cursor = connection.cursor()

    try:
        # Create Access Reader table
        cursor.execute("""
            CREATE TABLE access_reader_events (

                access_reader_event_id TEXT PRIMARY KEY,

                incident_id TEXT NOT NULL,

                storage_unit_id TEXT NOT NULL,

                access_reader_id TEXT NOT NULL,

                badge_id TEXT,

                access_attempted INTEGER,

                authorisation_status TEXT NOT NULL,

                access_timestamp TEXT NOT NULL
            )
        """)

        # Create indexes for easier searching
        cursor.execute("""
            CREATE INDEX idx_access_incident
            ON access_reader_events(incident_id)
        """)

        cursor.execute("""
            CREATE INDEX idx_access_storage
            ON access_reader_events(storage_unit_id)
        """)

        # Insert records
        cursor.executemany("""
            INSERT INTO access_reader_events (
                access_reader_event_id,
                incident_id,
                storage_unit_id,
                access_reader_id,
                badge_id,
                access_attempted,
                authorisation_status,
                access_timestamp
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            (
                record["access_reader_event_id"],
                record["incident_id"],
                record["storage_unit_id"],
                record["access_reader_id"],
                record.get("badge_id"),
                record["access_attempted"],
                record["authorisation_status"],
                record["access_timestamp"]
            )
            for record in data
        ])

        connection.commit()

        print("\nDatabase created successfully!")
        print(f"Database name: {DB_FILE.name}")

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()



# VERIFY DATABASE


def verify_database():

    connection = sqlite3.connect(DB_FILE)
    cursor = connection.cursor()

    try:
        # Count records
        cursor.execute("""
            SELECT COUNT(*)
            FROM access_reader_events
        """)

        total_records = cursor.fetchone()[0]

        print("\nDatabase verification")
        print("---------------------")
        print("Total records:", total_records)

        # Display table columns
        cursor.execute("""
            PRAGMA table_info(access_reader_events)
        """)

        columns = cursor.fetchall()

        print("\nTable columns:")

        for column in columns:
            print("-", column[1])

        # Display stored records
        cursor.execute("""
            SELECT *
            FROM access_reader_events
            ORDER BY access_reader_event_id
        """)

        records = cursor.fetchall()

        print("\nStored Access Reader records:")

        for record in records:
            print(record)

        if total_records != 20:
            raise ValueError(
                "Database verification failed: expected 20 records."
            )

        print("\nDatabase verification successful.")

    finally:
        connection.close()



# MAIN PROGRAM


def main():

    print("ACCESS READER DATABASE CREATION")
    print("--------------------------------")

    data = load_json()

    validate_data(data)

    create_database(data)

    verify_database()


if __name__ == "__main__":
    main()