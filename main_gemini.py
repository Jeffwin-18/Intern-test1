from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import sys
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError

BASE_DIR = Path(__file__).resolve().parent
INPUT_CANDIDATES = (
    BASE_DIR / "ritk" / "testing_data.json",
    BASE_DIR / "testing_data.json",
    BASE_DIR / "testing_data(1).json",
    BASE_DIR / "ritk" / "testing_data(1).json",
)
OUTPUT_JSON = BASE_DIR / "decision_results.json"
OUTPUT_CSV = BASE_DIR / "decision_results.csv"
DB_FILE = BASE_DIR / "phase2_results.db"

SIGNAL_WEIGHTS = {
    "person_present": 10,
    "access_attempt": 30,
    "door_opened_unexpectedly": 30,
    "impact_or_vibration": 25,
    "no_authorisation": 25,
    "loitering_or_repeated": 20,
    "unattended_object": 25,
    "access_blocked": 40,
    "after_hours": 10,
}
MODEL_SIGNAL_FIELDS = (
    "access_attempt",
    "door_opened_unexpectedly",
    "impact_or_vibration",
    "no_authorisation",
    "loitering_or_repeated",
    "unattended_object",
    "access_blocked",
    "authorized_activity_confirmed",
    "unknown_object_present",
)
VALID_CLASSIFICATIONS = {"False Alarm", "Obstruction", "Forced Entry"}


class SignalFlag(BaseModel):
    model_config = ConfigDict(extra="forbid")
    detected: bool = Field(description="True only when directly supported by supplied camera/sensor evidence.")
    evidence: str = Field(description="An exact quotation from supplied evidence; empty string when detected is false.")


class SignalExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    access_attempt: SignalFlag
    door_opened_unexpectedly: SignalFlag
    impact_or_vibration: SignalFlag
    no_authorisation: SignalFlag
    loitering_or_repeated: SignalFlag
    unattended_object: SignalFlag
    access_blocked: SignalFlag
    authorized_activity_confirmed: SignalFlag
    unknown_object_present: SignalFlag


# Use an explicit Gemini response schema instead of passing the Pydantic model
# directly. Pydantic's extra="forbid" emits additionalProperties=false, which
# the Gemini generateContent response_schema endpoint rejects as
# "additional_properties". Strict Pydantic validation still runs after parsing.
SIGNAL_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        name: {
            "type": "OBJECT",
            "properties": {
                "detected": {
                    "type": "BOOLEAN",
                    "description": "True only when directly supported by supplied camera/sensor evidence.",
                },
                "evidence": {
                    "type": "STRING",
                    "description": "An exact quotation from supplied evidence; empty when not detected.",
                },
            },
            "required": ["detected", "evidence"],
        }
        for name in MODEL_SIGNAL_FIELDS
    },
    "required": list(MODEL_SIGNAL_FIELDS),
}


def get_model_name() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()


def load_dataset(path: Optional[Path] = None) -> tuple[Path, list[dict]]:
    chosen = Path(path) if path else next((p for p in INPUT_CANDIDATES if p.exists()), None)
    if chosen is None or not chosen.exists():
        locations = "\n".join(str(p) for p in INPUT_CANDIDATES)
        raise FileNotFoundError(f"Could not find testing_data.json. Checked:\n{locations}")
    with chosen.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise ValueError("The test dataset must be a JSON list containing objects.")
    return chosen, data


def format_location(location: Any) -> str:
    if isinstance(location, str):
        return location.strip() or "Not provided"
    if isinstance(location, dict):
        parts = [
            location.get("building_name"),
            f"Floor {location['floor_number']}" if location.get("floor_number") is not None else None,
            location.get("zone"),
            location.get("aisle"),
        ]
        readable = ", ".join(str(part) for part in parts if part)
        specific = location.get("specific_location")
        return readable or (str(specific) if specific else "Not provided")
    return "Not provided"


def adapt_dataset_event(record: dict) -> dict:
    """Map Rithika's current flat record into Joshua's incident structure."""
    required = ("event_id", "incident_id", "storage_unit_id", "timestamp",
                "camera_event_id", "sensor_event_id")
    missing = [key for key in required if record.get(key) in (None, "")]
    if missing:
        raise ValueError(f"Record is missing required fields: {', '.join(missing)}")

    timestamp = record["timestamp"]
    camera_timestamp = record.get("camera_timestamp")
    sensor_timestamp = record.get("sensor_timestamp")

    camera_event = {
        "camera_event_id": record["camera_event_id"],
        "incident_id": record["incident_id"],
        "storage_unit_id": record["storage_unit_id"],
        "timestamp": camera_timestamp or timestamp,
        "camera_id": record.get("camera_id"),
        "detected_activity": record.get("camera_detected_activity", ""),
        "detection": record.get("camera_detection", ""),
        "movement_description": record.get("camera_movement_description", ""),
        "observation": record.get("camera_observation", ""),
    }
    sensor_event = {
        "sensor_event_id": record["sensor_event_id"],
        "incident_id": record["incident_id"],
        "storage_unit_id": record["storage_unit_id"],
        "timestamp": sensor_timestamp or timestamp,
        "sensor_id": record.get("sensor_id"),
        "detected_activity": record.get("sensor_detected_activity", ""),
        "motion_detected": record.get("sensor_motion_detected"),
        "activity_status": record.get("sensor_activity_status", ""),
        "observation": record.get("sensor_observation", ""),
    }

    separate_times_supplied = bool(camera_timestamp and sensor_timestamp)
    return {
        "incident_id": str(record["incident_id"]),
        "storage_unit_id": str(record["storage_unit_id"]),
        "source_event_id": str(record["event_id"]),
        "location": format_location(record.get("location")),
        "location_accuracy": record.get("location_accuracy", "Not provided by dataset"),
        "timestamp": timestamp,
        "camera_event": camera_event,
        "sensor_event": sensor_event,
        "time_correlation_basis": (
            "independent_camera_and_sensor_timestamps"
            if separate_times_supplied else "shared_parent_timestamp_assumption"
        ),
        "reference_labels": {
            "event_type": record.get("event_type"),
            "event_category": record.get("event_category"),
            "severity": record.get("severity"),
            "status": record.get("status"),
        },
        "raw_record": record,
    }


def evidence_payload(incident: dict) -> dict:
    """Only evidence fields are sent to Gemini; evaluation labels are excluded."""
    camera = incident["camera_event"]
    sensor = incident["sensor_event"]
    return {
        "incident_id": incident["incident_id"],
        "storage_unit_id": incident["storage_unit_id"],
        "location": incident["location"],
        "camera_event": {
            "camera_event_id": camera["camera_event_id"],
            "detected_activity": camera.get("detected_activity", ""),
            "detection": camera.get("detection", ""),
            "movement_description": camera.get("movement_description", ""),
            "observation": camera.get("observation", ""),
        },
        "sensor_event": {
            "sensor_event_id": sensor["sensor_event_id"],
            "detected_activity": sensor.get("detected_activity", ""),
            "motion_detected": sensor.get("motion_detected"),
            "activity_status": sensor.get("activity_status", ""),
            "observation": sensor.get("observation", ""),
        },
    }


def _normalise(value: str) -> str:
    return " ".join(value.casefold().split())


EVIDENCE_MARKERS = {
    "access_attempt": (
        "access attempt", "forced access", "tries the door", "try the door",
        "tries the door handle", "tries the handle", "trying the handle",
        "attempts the handle", "prying", "pry", "levers the door", "levers the unit door",
        "trying to enter", "attempt to enter", "pushes repeatedly against the unit door",
    ),
    "door_opened_unexpectedly": (
        "unexpected door opening", "door opened unexpectedly", "door opens unexpectedly",
        "unexpectedly opened", "gate opened unexpectedly", "door was opened without",
    ),
    "impact_or_vibration": ("impact", "vibration", "struck", "strike", "strong vibration"),
    "no_authorisation": (
        "no badge", "without a badge", "without badge", "no clearance",
        "without clearance", "no authorisation", "no authorization",
        "unauthorised", "unauthorized", "not authorised",
        "not authorized", "no access record", "access record unavailable",
    ),
    "loitering_or_repeated": (
        "loiter", "pacing", "paces", "waits beside", "waits near",
        "returns repeatedly", "returns to the unit", "repeated approach",
        "repeatedly", "several times", "for several minutes", "lingers",
        "separate bursts of movement",
    ),
    "unattended_object": (
        "unattended object", "unknown object left", "object left behind",
        "abandoned object", "package left behind", "left an item",
    ),
    "access_blocked": (
        "access is blocked", "blocks access", "blocking access", "blocked access",
        "blocks the doorway", "obstructs the door", "obstructing the entrance",
        "pallet blocking the door",
    ),
    "authorized_activity_confirmed": (
        "authorised", "authorized", "uniformed staff member",
        "scheduled patrol", "scheduled cleaning", "cleaner with a mop",
        "security guard", "guard on patrol",
    ),
    "unknown_object_present": ("unknown object", "unidentified object", "unknown package"),
}


def validate_evidence(payload: dict, extraction: SignalExtraction) -> None:
    camera = payload.get("camera_event", {})
    sensor = payload.get("sensor_event", {})
    allowed_source_fields = (
        camera.get("detected_activity", ""),
        camera.get("detection", ""),
        camera.get("movement_description", ""),
        camera.get("observation", ""),
        sensor.get("detected_activity", ""),
        sensor.get("activity_status", ""),
        sensor.get("observation", ""),
    )
    source_text = _normalise(" ".join(str(value) for value in allowed_source_fields if value))
    for field in MODEL_SIGNAL_FIELDS:
        flag = getattr(extraction, field)
        if not flag.detected:
            if flag.evidence.strip():
                raise ValueError(f"Hallucination check: {field} is false but contains evidence.")
            continue
        if not flag.evidence.strip():
            raise ValueError(f"Hallucination check: {field} is true but evidence is empty.")
        evidence = _normalise(flag.evidence)
        if evidence not in source_text:
            raise ValueError(f"Hallucination check: evidence for {field} is not present in input.")
        if not any(marker in evidence for marker in EVIDENCE_MARKERS[field]):
            raise ValueError(f"Hallucination check: quotation does not semantically support {field}.")


def check_correlation(incident: dict) -> list[str]:
    """Validate C1-C3. A shared parent timestamp is explicitly marked as an assumption."""
    reasons: list[str] = []
    camera = incident.get("camera_event")
    sensor = incident.get("sensor_event")
    if not isinstance(camera, dict) or not camera:
        reasons.append("Camera event is missing.")
    if not isinstance(sensor, dict) or not sensor:
        reasons.append("Sensor event is missing.")
    if reasons:
        return reasons

    if not camera.get("camera_event_id"):
        reasons.append("camera_event_id is missing.")
    if not sensor.get("sensor_event_id"):
        reasons.append("sensor_event_id is missing.")

    for name, event in (("camera_event", camera), ("sensor_event", sensor)):
        if event.get("incident_id") != incident.get("incident_id"):
            reasons.append(f"{name} incident_id does not match the parent incident.")
        if event.get("storage_unit_id") != incident.get("storage_unit_id"):
            reasons.append(f"{name} storage_unit_id does not match the parent incident.")

    try:
        camera_time = datetime.fromisoformat(camera["timestamp"])
        sensor_time = datetime.fromisoformat(sensor["timestamp"])
        if camera_time.tzinfo is None or sensor_time.tzinfo is None:
            reasons.append("Timestamps must include an explicit timezone.")
        else:
            gap = abs((camera_time - sensor_time).total_seconds())
            if gap > 60:
                reasons.append(f"Camera and sensor timestamps differ by {gap:.1f} seconds (maximum 60).")
    except (KeyError, TypeError, ValueError):
        reasons.append("A camera or sensor timestamp is missing or invalid.")

    return reasons


def after_hours_flag(timestamp: str) -> SignalFlag:
    """Joshua defines after-hours as outside 08:00 to 17:00; calculated in Python."""
    parsed = datetime.fromisoformat(timestamp)
    if parsed.tzinfo is None:
        raise ValueError("The incident timestamp must include a timezone.")
    ist = timezone(timedelta(hours=5, minutes=30))
    local_time = parsed.astimezone(ist).timetz().replace(tzinfo=None)
    is_after = local_time < time(8, 0) or local_time > time(17, 0)
    return SignalFlag(detected=is_after, evidence=timestamp if is_after else "")


def person_present_flag(incident: dict) -> SignalFlag:
    detection = str(incident["camera_event"].get("detection", "")).strip().casefold()
    is_person = detection == "person"
    return SignalFlag(detected=is_person, evidence="Person" if is_person else "")


def extract_signals(client: Any, incident: dict) -> SignalExtraction:
    payload = evidence_payload(incident)
    prompt = f"""
You extract only evidence-supported signals from synthetic self-storage camera and sensor records.
Do NOT classify the incident, calculate a score, determine risk, or select actions.
Python applies the approved rules.

For each field:
- Set detected=true only if the supplied camera/sensor fields directly support it.
- When true, evidence must be a short exact quotation copied from one supplied field.
- When false, evidence must be an empty string.
- Presence of a person does not prove lack of authorisation.
- "Unexpected" sensor status alone does not prove a door opened.
- An unknown shape is not an unattended object unless an object is explicitly described as left behind.
- An object near a door is not access_blocked unless it explicitly blocks access.
- "No visible uniform" alone does not prove no authorisation; require explicit evidence of no badge,
  no clearance, no authorisation, or no access record.
- "Authorized activity" requires explicit supporting evidence such as a staff member on a scheduled,
  expected or authorised task.
- Do not use or infer dataset status, severity, event category, or event type labels.

Return every required field in the provided JSON schema.

Evidence:
{json.dumps(payload, ensure_ascii=False, indent=2)}
"""
    response = client.models.generate_content(
        model=get_model_name(),
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": SIGNAL_RESPONSE_SCHEMA,
            "temperature": 0,
        },
    )
    if not getattr(response, "text", None):
        raise ValueError("Gemini returned an empty Structured Output response.")
    try:
        extraction = SignalExtraction.model_validate_json(response.text)
    except ValidationError as exc:
        raise ValueError(f"Gemini returned invalid structured output: {exc}") from exc
    validate_evidence(payload, extraction)
    return extraction


def all_signals(incident: dict, extraction: SignalExtraction) -> dict[str, SignalFlag]:
    values = {name: getattr(extraction, name) for name in MODEL_SIGNAL_FIELDS}
    values["person_present"] = person_present_flag(incident)
    values["after_hours"] = after_hours_flag(incident["timestamp"])
    return values


def calculate_threat_score(incident: dict, extraction: SignalExtraction) -> tuple[int, dict[str, SignalFlag]]:
    signals = all_signals(incident, extraction)
    authorised = extraction.authorized_activity_confirmed.detected
    critical = (
        signals["access_attempt"].detected,
        signals["door_opened_unexpectedly"].detected,
        signals["access_blocked"].detected,
        extraction.unknown_object_present.detected,
    )
    if authorised and not any(critical):
        return 10, signals

    total = sum(weight for name, weight in SIGNAL_WEIGHTS.items() if signals[name].detected)
    return min(total, 100), signals


def risk_level_for(score: int) -> str:
    if isinstance(score, bool) or not isinstance(score, int) or not 0 <= score <= 100:
        raise ValueError("Threat score must be an integer between 0 and 100.")
    if score <= 30:
        return "Low"
    if score <= 70:
        return "Medium"
    return "High"


def safety_or_out_of_scope_reason(incident: dict) -> Optional[str]:
    camera_text = " ".join(str(incident["camera_event"].get(k, "")) for k in
                           ("detected_activity", "movement_description", "observation")).casefold()
    sensor_text = " ".join(str(incident["sensor_event"].get(k, "")) for k in
                           ("detected_activity", "observation")).casefold()
    combined = f"{camera_text} {sensor_text}"
    if any(word in combined for word in ("person fall", "person is lying on the floor", "falling stock", "person drops")):
        return "Possible safety/distress or falling-stock event; the three security classifications do not cover it."
    return None


def classify_incident(incident: dict, extraction: SignalExtraction, score: int,
                      correlation_reasons: list[str]) -> tuple[Optional[str], bool]:
    if correlation_reasons or safety_or_out_of_scope_reason(incident):
        return None, True

    signals = all_signals(incident, extraction)
    access_attempt = signals["access_attempt"].detected
    unexpected_opening = signals["door_opened_unexpectedly"].detected
    access_blocked = signals["access_blocked"].detected
    no_authorisation = signals["no_authorisation"].detected

    if (access_attempt or unexpected_opening) and no_authorisation and score >= 71:
        return "Forced Entry", False

    if access_blocked and not access_attempt and not unexpected_opening:
        return "Obstruction", False

    if not access_attempt and not unexpected_opening and not access_blocked and score <= 30:
        return "False Alarm", False

    return None, True


def recommended_action_for(classification: Optional[str]) -> str:
    if classification == "False Alarm":
        return "Log the event for reference. No further action is needed."
    if classification == "Obstruction":
        return "Create an incident record and ask the facility manager to check and clear the access."
    if classification == "Forced Entry":
        return "Notify the facility manager urgently and create an incident record."
    return "Create an incident record and ask the facility manager to verify the situation."


def build_explanation(incident: dict, extraction: SignalExtraction, classification: Optional[str]) -> str:
    camera_text = str(incident["camera_event"].get("observation") or
                      incident["camera_event"].get("detected_activity") or "Camera activity")
    sensor_text = str(incident["sensor_event"].get("observation") or
                      incident["sensor_event"].get("detected_activity") or "sensor activity")
    observed = str(incident["camera_event"].get("detected_activity") or "Observed activity")
    if classification == "False Alarm":
        return f"{observed} was detected. No access attempt, unexpected door opening or blocked access was found."
    if classification == "Obstruction":
        return f"{camera_text} Access is blocked. No entry attempt or unexpected door opening was detected."
    if classification == "Forced Entry":
        return f"{camera_text} {sensor_text} No valid authorisation was found in the supplied evidence."
    return f"{observed} was detected, but there is not enough verified information to decide. Please verify."


def route_actions(incident_id: str, classification: Optional[str], score: int,
                  verification_required: bool) -> list[dict]:
    """Joshua's routing table, in priority order. Python's table is authoritative."""
    if classification == "False Alarm" and not verification_required:
        return [{
            "name": "log_security_event",
            "args": {"incident_id": incident_id,
                     "summary": f"False Alarm event recorded; threat score {score}."},
        }]

    if classification == "Forced Entry":
        priority = "urgent"
    elif classification == "Obstruction":
        priority = "urgent" if score >= 71 else "normal"
    else:
        priority = "urgent" if score >= 71 else "normal"

    return [
        {"name": "record_incident", "args": {
            "incident_id": incident_id,
            "classification": classification or "Verification Required",
            "threat_score": score,
            "risk_level": risk_level_for(score),
        }},
        {"name": "notify_facility_manager", "args": {
            "incident_id": incident_id, "priority": priority,
        }},
    ]


def build_function_tools() -> list[dict]:
    return [{
        "function_declarations": [
            {
                "name": "record_incident",
                "description": "Record the already validated incident decision in the local database.",
                "parameters": {"type": "OBJECT", "properties": {
                    "incident_id": {"type": "STRING"},
                    "classification": {"type": "STRING"},
                    "threat_score": {"type": "INTEGER"},
                    "risk_level": {"type": "STRING"},
                }, "required": ["incident_id", "classification", "threat_score", "risk_level"]},
            },
            {
                "name": "notify_facility_manager",
                "description": "Create a local notification outbox entry after human approval; no external message is sent.",
                "parameters": {"type": "OBJECT", "properties": {
                    "incident_id": {"type": "STRING"},
                    "priority": {"type": "STRING", "enum": ["normal", "urgent"]},
                }, "required": ["incident_id", "priority"]},
            },
            {
                "name": "log_security_event",
                "description": "Record a False Alarm event locally without notifying the manager.",
                "parameters": {"type": "OBJECT", "properties": {
                    "incident_id": {"type": "STRING"},
                    "summary": {"type": "STRING"},
                }, "required": ["incident_id", "summary"]},
            },
        ]
    }]


def request_function_calls(client: Any, decision: dict) -> list[dict]:
    policy = """
Choose function calls according to this exact routing table:
1. Forced Entry: record_incident and notify_facility_manager(priority=urgent).
2. Verification required with score >= 71: record_incident and notify_facility_manager(priority=urgent).
3. Verification required with score <= 70: record_incident and notify_facility_manager(priority=normal).
4. Obstruction with score >= 71: record_incident and notify_facility_manager(priority=urgent).
5. Obstruction with score <= 70: record_incident and notify_facility_manager(priority=normal).
6. False Alarm: log_security_event only.
Return only the requested function calls. Do not invent actions or alter arguments.
"""
    prompt = f"{policy}\nValidated decision:\n{json.dumps(decision, ensure_ascii=False, indent=2)}"
    response = client.models.generate_content(
        model=get_model_name(),
        contents=prompt,
        config={"tools": build_function_tools(), "temperature": 0},
    )
    calls: list[dict] = []
    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in (getattr(content, "parts", None) or []):
            function_call = getattr(part, "function_call", None)
            if function_call and getattr(function_call, "name", None):
                args = getattr(function_call, "args", {}) or {}
                calls.append({"name": function_call.name, "args": dict(args)})
    return calls


def function_calls_match(actual: list[dict], expected: list[dict]) -> bool:
    """Compare function calls independent of order while validating their arguments.

    The expected-call argument dictionary defines which arguments are required.
    This supports focused unit tests with partial argument sets as well as the
    complete production routing calls generated by route_actions().
    """
    if not isinstance(actual, list) or not isinstance(expected, list):
        return False
    if len(actual) != len(expected):
        return False

    remaining = expected.copy()

    for actual_call in actual:
        if not isinstance(actual_call, dict):
            return False

        actual_name = actual_call.get("name")
        actual_args = actual_call.get("args", {})
        if not isinstance(actual_args, dict):
            return False

        matched_index = None

        for index, expected_call in enumerate(remaining):
            if not isinstance(expected_call, dict):
                continue
            if actual_name != expected_call.get("name"):
                continue

            expected_args = expected_call.get("args", {})
            if not isinstance(expected_args, dict):
                continue

            # Reject missing or unexpected arguments. The expected dictionary
            # may intentionally contain only a subset for unit-level checks.
            if set(actual_args) != set(expected_args):
                continue

            valid = True
            for key, expected_value in expected_args.items():
                actual_value = actual_args.get(key)

                if actual_name == "record_incident" and key == "classification":
                    if not isinstance(actual_value, str):
                        valid = False
                        break
                    if actual_value.strip().casefold() != str(expected_value).strip().casefold():
                        valid = False
                        break
                elif actual_name == "log_security_event" and key == "summary":
                    # Gemini may phrase the event summary differently. Its
                    # presence is required, but Python's deterministic route
                    # remains authoritative for the action itself.
                    if not isinstance(actual_value, str) or not actual_value.strip():
                        valid = False
                        break
                elif actual_value != expected_value:
                    valid = False
                    break

            if valid:
                matched_index = index
                break

        if matched_index is None:
            return False

        remaining.pop(matched_index)

    return not remaining


def init_database() -> None:
    with sqlite3.connect(DB_FILE) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS batch_decisions (
                incident_id TEXT PRIMARY KEY,
                input_json TEXT NOT NULL,
                decision_json TEXT NOT NULL,
                action_status TEXT NOT NULL,
                approval_status TEXT NOT NULL,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS action_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                incident_id TEXT NOT NULL,
                function_name TEXT NOT NULL,
                arguments_json TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS notification_outbox (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                incident_id TEXT NOT NULL,
                priority TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS security_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                incident_id TEXT NOT NULL,
                summary TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)


def save_decision(incident: dict, decision: dict) -> None:
    init_database()
    with sqlite3.connect(DB_FILE) as connection:
        connection.execute("""
            INSERT INTO batch_decisions
                (incident_id, input_json, decision_json, action_status, approval_status)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(incident_id) DO UPDATE SET
                input_json=excluded.input_json,
                decision_json=excluded.decision_json,
                action_status=excluded.action_status,
                approval_status=excluded.approval_status,
                updated_at=CURRENT_TIMESTAMP
        """, (
            incident["incident_id"],
            json.dumps(incident, ensure_ascii=False),
            json.dumps(decision, ensure_ascii=False),
            decision.get("action_status", "Pending"),
            decision.get("approval_status", "Pending"),
        ))


def execute_approved_actions(incident_id: str, actions: list[dict]) -> None:
    """Execute only Python's validated routing-table actions; notifications are queued locally."""
    with sqlite3.connect(DB_FILE) as connection:
        for action in actions:
            name = action["name"]
            args = action["args"]
            if args.get("incident_id") != incident_id:
                raise ValueError("Action incident_id does not match approved incident.")
            if name == "record_incident":
                pass
            elif name == "notify_facility_manager":
                connection.execute(
                    "INSERT INTO notification_outbox (incident_id, priority, status) VALUES (?, ?, ?)",
                    (incident_id, args["priority"], "Queued - not sent"),
                )
            elif name == "log_security_event":
                connection.execute(
                    "INSERT INTO security_events (incident_id, summary) VALUES (?, ?)",
                    (incident_id, args["summary"]),
                )
            else:
                raise ValueError(f"Function is not allowlisted: {name}")
            connection.execute(
                "INSERT INTO action_log (incident_id, function_name, arguments_json, status) VALUES (?, ?, ?, ?)",
                (incident_id, name, json.dumps(args, ensure_ascii=False), "Executed locally"),
            )


def evaluate_one(client: Any, record: dict) -> tuple[dict, dict, list[dict]]:
    incident = adapt_dataset_event(record)
    correlation_reasons = check_correlation(incident)
    extraction = extract_signals(client, incident)
    score, signals = calculate_threat_score(incident, extraction)
    classification, verification_required = classify_incident(
        incident, extraction, score, correlation_reasons
    )
    scope_reason = safety_or_out_of_scope_reason(incident)
    if scope_reason:
        verification_required = True

    warnings = []
    if incident["time_correlation_basis"] == "shared_parent_timestamp_assumption":
        warnings.append(
            "One or both stream-specific timestamps are absent; the parent timestamp is used "
            "where missing, so the <=60-second relationship is partly assumed rather than independently measured."
        )

    result = {
        "incident_id": incident["incident_id"],
        "source_event_id": incident["source_event_id"],
        "storage_unit_id": incident["storage_unit_id"],
        "location": incident["location"],
        "location_accuracy": incident["location_accuracy"],
        "camera_event_id": incident["camera_event"]["camera_event_id"],
        "sensor_event_id": incident["sensor_event"]["sensor_event_id"],
        "classification": classification,
        "threat_score": score,
        "risk_level": risk_level_for(score),
        "explanation": build_explanation(incident, extraction, classification),
        "recommended_action": recommended_action_for(classification),
        "verification_required": verification_required,
        "validation_reasons": correlation_reasons,
        "scope_review_reason": scope_reason,
        "correlation_status": (
            "Verified from separate camera/sensor timestamps"
            if incident["time_correlation_basis"] == "independent_camera_and_sensor_timestamps"
            else "IDs verified; shared parent timestamp assumption"
        ),
        "correlation_warnings": warnings,
        "signals": {name: flag.model_dump() for name, flag in signals.items()},
        "dataset_reference_labels": incident["reference_labels"],
        "action_status": "Pending",
        "approval_status": "Pending",
    }

    actions = route_actions(incident["incident_id"], classification, score, verification_required)
    try:
        actual_calls = request_function_calls(client, result)
        matched = function_calls_match(actual_calls, actions)
        result["gemini_function_calls"] = actual_calls
        result["function_call_validation"] = "Passed" if matched else "Failed - routing table retained"
        result["function_call_mismatch"] = not matched
    except Exception as exc:
        result["gemini_function_calls"] = []
        result["function_call_validation"] = f"Failed - {type(exc).__name__}: {exc}"
        result["function_call_mismatch"] = True

    return incident, result, actions


def write_outputs(results: list[dict]) -> None:
    OUTPUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    columns = [
        "source_event_id", "incident_id", "storage_unit_id", "threat_score",
        "risk_level", "classification", "verification_required",
        "recommended_action", "approval_status", "action_status",
        "function_call_validation", "processing_error",
    ]
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Gemini-powered Phase 2 batch triage.")
    parser.add_argument("--approve", action="store_true",
                        help="Prompt for human approval of each incident's deterministic actions.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only the first N records (useful for a small smoke test).")
    args = parser.parse_args(argv)

    load_dotenv(BASE_DIR / ".env", override=False)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY is missing from the project .env file.", file=sys.stderr)
        return 2

    try:
        dataset_path, records = load_dataset()
    except Exception as exc:
        print(f"ERROR loading dataset: {exc}", file=sys.stderr)
        return 2

    if args.limit is not None:
        if args.limit < 1:
            print("ERROR: --limit must be at least 1.", file=sys.stderr)
            return 2
        records = records[:args.limit]

    try:
        from google import genai
        client = genai.Client(api_key=api_key)
    except Exception as exc:
        print(f"ERROR initializing Gemini client: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    init_database()
    results: list[dict] = []

    print(f"Dataset: {dataset_path}")
    print(f"Model: {get_model_name()}")
    print(f"Records to process: {len(records)}")
    print("Human approval: enabled (interactive)" if args.approve else "Human approval: not requested; actions will remain pending")
    for index, record in enumerate(records, start=1):
        incident_id = str(record.get("incident_id", f"INVALID-{index}"))
        try:
            incident, result, actions = evaluate_one(client, record)
            if args.approve:
                print(f"\n[{index}/{len(records)}] {incident_id}")
                print(f"Decision: {result['classification'] or 'Verification Required'} | "
                      f"Score: {result['threat_score']}/100 | {result['risk_level']}")
                print(f"Routing-table actions: {json.dumps(actions, ensure_ascii=False)}")
                print("Gemini function-call check:", result["function_call_validation"])
                approval = input("Approve these local actions? Type YES to approve: ").strip()
                if approval == "YES":
                    execute_approved_actions(incident_id, actions)
                    result["approval_status"] = "Approved"
                    result["action_status"] = "Executed locally / notification queued"
                else:
                    result["approval_status"] = "Rejected"
                    result["action_status"] = "Not executed"
            else:
                result["approval_status"] = "Pending"
                result["action_status"] = "Pending"
            save_decision(incident, result)
            results.append(result)
            print(f"[{index}/{len(records)}] {incident_id}: {result['threat_score']}/100 | "
                  f"{result['risk_level']} | {result['classification'] or 'Verification Required'}")
        except Exception as exc:
            failure = {
                "source_event_id": record.get("event_id"),
                "incident_id": incident_id,
                "storage_unit_id": record.get("storage_unit_id"),
                "classification": None,
                "threat_score": None,
                "risk_level": None,
                "verification_required": True,
                "validation_reasons": [],
                "processing_error": f"{type(exc).__name__}: {exc}",
                "action_status": "Not executed",
                "approval_status": "Not requested",
            }
            results.append(failure)
            print(f"[{index}/{len(records)}] {incident_id}: ERROR - {failure['processing_error']}", file=sys.stderr)
        write_outputs(results)

    counts: dict[str, int] = {}
    for item in results:
        label = item.get("classification") or "Verification Required"
        counts[label] = counts.get(label, 0) + 1
    errors = sum("processing_error" in item for item in results)
    mismatches = sum(bool(item.get("function_call_mismatch")) for item in results)
    print("\n========== BATCH SUMMARY ==========")
    print(f"Completed decisions: {len(results) - errors}/{len(records)}")
    print(f"Processing errors: {errors}")
    print(f"Classification counts: {counts}")
    print(f"Gemini function-call mismatches/errors: {mismatches}")
    print(f"JSON output: {OUTPUT_JSON}")
    print(f"CSV output: {OUTPUT_CSV}")
    print(f"SQLite database: {DB_FILE}")
    if errors:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
