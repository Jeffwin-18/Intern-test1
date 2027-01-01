from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sqlite3
import sys
import time as time_module
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

BASE_DIR = Path(__file__).resolve().parent
INPUT_CANDIDATES = (
    BASE_DIR / "ritk" / "testing_data.json",
    BASE_DIR / "testing_data.json",
    BASE_DIR / "testing_data(1).json",
    BASE_DIR / "ritk" / "testing_data(1).json",
)
OUTPUT_JSON = BASE_DIR / "decision_results_groq.json"
OUTPUT_CSV = BASE_DIR / "decision_results_groq.csv"
DB_FILE = BASE_DIR / "phase2_results_groq.db"

# Groq free-plan pacing: the default 6.2 seconds keeps sequential calls
# below the documented 10 requests/minute limit for the selected model.
# Confirm the exact current quota in your Groq Console before increasing it.
MIN_API_INTERVAL_SECONDS = max(
    0.0, float(os.getenv("GROQ_MIN_REQUEST_INTERVAL_SECONDS", "6.2"))
)
MAX_API_RETRIES = max(0, int(os.getenv("GROQ_MAX_RETRIES", "4")))
_LAST_API_REQUEST_AT = 0.0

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
    _validation_notes: list[str] = PrivateAttr(default_factory=list)
    _review_required: bool = PrivateAttr(default=False)
    access_attempt: SignalFlag
    door_opened_unexpectedly: SignalFlag
    impact_or_vibration: SignalFlag
    no_authorisation: SignalFlag
    loitering_or_repeated: SignalFlag
    unattended_object: SignalFlag
    access_blocked: SignalFlag
    authorized_activity_confirmed: SignalFlag
    unknown_object_present: SignalFlag


# Portable JSON schema used by validation/tests and legacy Gemini mocks.
# Groq strict mode requires additionalProperties=false on every object, so a
# separate strict schema is constructed for actual Groq requests below.
SIGNAL_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        name: {
            "type": "object",
            "properties": {
                "detected": {
                    "type": "boolean",
                    "description": "True only when directly supported by supplied camera/sensor evidence.",
                },
                "evidence": {
                    "type": "string",
                    "description": "An exact quotation from supplied evidence; empty when not detected.",
                },
            },
            "required": ["detected", "evidence"],
        }
        for name in MODEL_SIGNAL_FIELDS
    },
    "required": list(MODEL_SIGNAL_FIELDS),
}

SIGNAL_GROQ_STRICT_SCHEMA = {
    **SIGNAL_RESPONSE_SCHEMA,
    "properties": {
        name: {**field_schema, "additionalProperties": False}
        for name, field_schema in SIGNAL_RESPONSE_SCHEMA["properties"].items()
    },
    "additionalProperties": False,
}


def get_model_name() -> str:
    return os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b").strip()


def _throttle_api_request() -> None:
    """Keep sequential Groq requests below the configured request-per-minute rate."""
    global _LAST_API_REQUEST_AT
    now = time_module.monotonic()
    wait_for = MIN_API_INTERVAL_SECONDS - (now - _LAST_API_REQUEST_AT)
    if wait_for > 0:
        time_module.sleep(wait_for)
    _LAST_API_REQUEST_AT = time_module.monotonic()


def _retry_delay_seconds(error: Exception, attempt: int) -> Optional[float]:
    """Return a delay for transient rate-limit/server errors; None for other failures."""
    message = str(error)
    status_code = getattr(error, "status_code", None)
    is_rate_limit = status_code == 429 or "429" in message or "rate limit" in message.casefold()
    is_server_error = (
        (isinstance(status_code, int) and 500 <= status_code <= 599)
        or any(code in message for code in ("500", "502", "503", "504"))
        or "temporarily unavailable" in message.casefold()
    )
    if not (is_rate_limit or is_server_error):
        return None

    # Retry-After is preferred when the SDK exposes the response headers.
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        retry_after = headers.get("retry-after") or headers.get("Retry-After")
        if retry_after:
            try:
                return max(1.0, float(retry_after) + 0.5)
            except (TypeError, ValueError):
                pass

    patterns = (
        r"try again in\s+([0-9]+(?:\.[0-9]+)?)s",
        r"retry in\s+([0-9]+(?:\.[0-9]+)?)s",
        r"retry-after[:= ]+([0-9]+(?:\.[0-9]+)?)",
    )
    for pattern in patterns:
        match = re.search(pattern, message, flags=re.IGNORECASE)
        if match:
            return max(1.0, float(match.group(1)) + 0.75)

    if is_rate_limit:
        return max(10.0, MIN_API_INTERVAL_SECONDS * 2)
    return min(5.0 * (2 ** attempt), 30.0)


def chat_completion_with_retry(client: Any, **kwargs: Any) -> Any:
    """Call Groq, with a compatibility path for legacy Gemini-style unit-test mocks."""
    # Production clients created in main() always expose client.chat. This
    # fallback only keeps older tests/mocks that expose client.models working.
    if not hasattr(client, "chat") and hasattr(client, "models"):
        response_format = kwargs.get("response_format") or {}
        if response_format.get("type") == "json_schema":
            schema = response_format.get("json_schema", {}).get("schema", SIGNAL_RESPONSE_SCHEMA)
            config = {"response_mime_type": "application/json", "response_schema": schema, "temperature": 0}
        else:
            config = {"tools": kwargs.get("tools", []), "temperature": 0}
        messages = kwargs.get("messages", [])
        contents = "\n\n".join(str(message.get("content", "")) for message in messages)
        return client.models.generate_content(
            model=kwargs.get("model", get_model_name()), contents=contents, config=config
        )

    for attempt in range(MAX_API_RETRIES + 1):
        _throttle_api_request()
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as exc:
            delay = _retry_delay_seconds(exc, attempt)
            if delay is None or attempt >= MAX_API_RETRIES:
                raise
            print(
                f"Groq transient error ({type(exc).__name__}); "
                f"retrying in {delay:.1f}s "
                f"(attempt {attempt + 1}/{MAX_API_RETRIES}).",
                file=sys.stderr,
            )
            time_module.sleep(delay)

    raise RuntimeError("Groq request retry loop ended unexpectedly.")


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
    """Only evidence fields are sent to Groq; evaluation labels are excluded."""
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
        "access attempt", "attempt", "tries", "trying", "tried", "prying", "pry",
        "forced access", "force the door", "door handle", "tries the handle",
        "trying the handle", "tugs the handle", "pulls the handle", "pushes against",
        "pushes repeatedly against", "pushes repeatedly against the unit door",
        "levers the unit door", "levers the door", "levering", "trying to enter",
        "attempt to enter", "manipulates the lock", "repeatedly against the unit door",
        "tries to force open", "tries to force open a storage unit",
    ),
    "door_opened_unexpectedly": (
        "unexpected door opening", "door opened unexpectedly", "door opens unexpectedly",
        "unexpectedly opened", "gate opened unexpectedly", "door was opened without",
        "opened without authorisation", "opened without authorization",
    ),
    "impact_or_vibration": (
        "impact", "vibration", "vibrat", "struck", "strike", "hit", "banged",
        "bang", "knock", "thud", "collision", "shak", "jolt", "bump",
        "shudder", "rattl", "rumbled", "mechanical shock", "lands on the floor",
        "landed on the floor", "falls to the floor", "fell to the floor",
        "tips off a shelf", "falls off a shelf", "drops onto the floor",
        "hits the floor", "hit the floor", "strikes the floor",
    ),
    "no_authorisation": (
        "no badge", "without a badge", "without badge", "no clearance",
        "without clearance", "no authorisation", "no authorization",
        "unauthorised", "unauthorized", "not authorised",
        "not authorized", "no access record", "access record unavailable",
        "badge not detected", "no valid credential",
    ),
    "loitering_or_repeated": (
        "loiter", "pacing", "paces", "waits beside", "waits near",
        "returns repeatedly", "returns to the unit", "repeated approach",
        "repeatedly", "several times", "for several minutes", "lingers",
        "lingering", "separate bursts of movement", "remains near",
        "stays near the unit",
    ),
    "unattended_object": (
        "unattended object", "unknown object left", "object left behind",
        "abandoned object", "package left behind", "left an item",
        "package was left", "object was left",
    ),
    "access_blocked": (
        "access is blocked", "blocks access", "blocking access", "blocked access",
        "blocks the doorway", "obstructs the door", "obstructing the entrance",
        "pallet blocking the door", "doorway is obstructed",
    ),
    "unknown_object_present": (
        "unknown object", "unidentified object", "unknown package",
        "unidentified package", "unrecognised object", "unrecognized object",
    ),
}

AUTHORIZATION_EVIDENCE_MARKERS = (
    "authorised", "authorized", "scheduled", "approved", "permitted",
    "expected task", "assigned task", "routine patrol", "security patrol",
    "guard patrol", "staff patrol", "on duty", "scheduled cleaning",
    "scheduled maintenance", "maintenance visit", "cleaner with a mop",
    "staff member carrying out", "employee carrying out assigned",
)

# These cues describe an action at the door rather than mere presence or inspection.
DIRECT_ACCESS_ACTION_MARKERS = (
    "pushes repeatedly against the unit door", "pushes against the unit door",
    "levers the unit door", "levers the door", "tries the door handle",
    "trying the door handle", "tugs the handle", "pulls the handle",
    "manipulates the lock", "prying", "pry", "tries to force open",
    "tries to force open a storage unit", "attempt to enter without",
    "trying to enter without",
)

DIRECT_IMPACT_MARKERS = (
    "lands on the floor", "landed on the floor", "falls to the floor",
    "fell to the floor", "tips off a shelf", "falls off a shelf",
    "drops onto the floor", "hits the floor", "hit the floor",
    "strikes the floor", "struck the floor",
)

DIRECT_UNKNOWN_OBJECT_MARKERS = (
    "unknown object", "unidentified object", "unknown package",
    "unidentified package", "unrecognised object", "unrecognized object",
    "unknown item", "unidentified item", "unknown parcel", "unidentified parcel",
)

ROUTINE_EXPECTED_ACTIVITY_LABELS = {
    "cleaning", "stock handling", "routine inspection",
}


def _is_expected_routine_activity(payload: Optional[dict]) -> bool:
    if not isinstance(payload, dict):
        return False
    camera = payload.get("camera_event", {})
    sensor = payload.get("sensor_event", {})
    camera_activity = _normalise(str(camera.get("detected_activity", "")))
    sensor_activity = _normalise(str(sensor.get("detected_activity", "")))
    sensor_status = _normalise(str(sensor.get("activity_status", "")))
    return (
        camera_activity == sensor_activity
        and camera_activity in ROUTINE_EXPECTED_ACTIVITY_LABELS
        and sensor_status == "expected"
    )


def _evidence_supports(field: str, evidence: str, payload: Optional[dict] = None) -> bool:
    normalized = _normalise(evidence)
    if field == "authorized_activity_confirmed":
        negative = (
            "unauthorized", "unauthorised", "not authorized", "not authorised",
            "unexpected", "not expected",
        )
        if any(marker in normalized for marker in negative):
            return False
        if normalized == "expected" and _is_expected_routine_activity(payload):
            return True
        return any(marker in normalized for marker in AUTHORIZATION_EVIDENCE_MARKERS)
    return any(marker in normalized for marker in EVIDENCE_MARKERS[field])


def _payload_source_values(payload: dict) -> list[str]:
    camera = payload.get("camera_event", {})
    sensor = payload.get("sensor_event", {})
    keys = ("detected_activity", "detection", "movement_description", "observation")
    values = [str(camera.get(key, "")) for key in keys]
    values.extend(str(sensor.get(key, "")) for key in
                  ("detected_activity", "activity_status", "observation"))
    return [value for value in values if value]


def _find_source_quote(payload: dict, markers: tuple[str, ...]) -> str:
    """Return an exact source substring matching one of the direct evidence cues."""
    for source in _payload_source_values(payload):
        for marker in markers:
            match = re.search(re.escape(marker), source, flags=re.IGNORECASE)
            if match:
                return source[match.start():match.end()]
    return ""


def apply_evidence_grounding_rules(payload: dict, extraction: SignalExtraction) -> None:
    """Repair only deterministic, directly evidenced cases; ambiguous model claims require review."""
    notes: list[str] = []
    camera = payload.get("camera_event", {})
    sensor = payload.get("sensor_event", {})
    camera_activity = _normalise(str(camera.get("detected_activity", "")))
    sensor_activity = _normalise(str(sensor.get("detected_activity", "")))
    sensor_status = _normalise(str(sensor.get("activity_status", "")))
    expected_routine = _is_expected_routine_activity(payload)

    # A matching routine-work label in both streams plus an explicit Expected
    # sensor status is sufficient for a routine-authorisation confirmation.
    if _is_expected_routine_activity(payload):
        extraction.authorized_activity_confirmed = SignalFlag(
            detected=True, evidence=str(sensor.get("activity_status", "Expected")).strip()
        )
        notes.append(
            "Authorised routine activity confirmed from matching camera/sensor activity labels and the sensor's Expected status."
        )

    access_quote = _find_source_quote(payload, DIRECT_ACCESS_ACTION_MARKERS)
    if access_quote and extraction.access_attempt.detected:
        current = extraction.access_attempt
        if not _evidence_supports("access_attempt", current.evidence, payload):
            extraction.access_attempt = SignalFlag(detected=True, evidence=access_quote)
            notes.append("Access-attempt evidence was anchored to an explicit door-manipulation action in the source record.")
    elif extraction.access_attempt.detected and not access_quote:
        extraction.access_attempt = SignalFlag(detected=False, evidence="")
        notes.append(
            "The model's access_attempt claim was not supported by a direct manipulation/forced-entry action; it was suppressed and sent for manual verification."
        )
        if not expected_routine:
            extraction._review_required = True

    impact_quote = _find_source_quote(payload, DIRECT_IMPACT_MARKERS)
    if impact_quote and extraction.impact_or_vibration.detected:
        current = extraction.impact_or_vibration
        if not _evidence_supports("impact_or_vibration", current.evidence):
            extraction.impact_or_vibration = SignalFlag(detected=True, evidence=impact_quote)
            notes.append("Impact evidence was anchored to the observed object falling and landing on the floor.")
    elif extraction.impact_or_vibration.detected and not _evidence_supports(
        "impact_or_vibration", extraction.impact_or_vibration.evidence, payload
    ):
        extraction.impact_or_vibration = SignalFlag(detected=False, evidence="")
        notes.append(
            "The model's impact_or_vibration claim lacked a direct impact/vibration cue; it was suppressed and sent for manual verification."
        )
        extraction._review_required = True

    unknown_object_quote = _find_source_quote(payload, DIRECT_UNKNOWN_OBJECT_MARKERS)
    if unknown_object_quote and extraction.unknown_object_present.detected:
        current = extraction.unknown_object_present
        if not _evidence_supports("unknown_object_present", current.evidence, payload):
            extraction.unknown_object_present = SignalFlag(detected=True, evidence=unknown_object_quote)
            notes.append("Unknown-object evidence was anchored to an explicit unidentified object/item description.")
    elif extraction.unknown_object_present.detected and not unknown_object_quote:
        extraction.unknown_object_present = SignalFlag(detected=False, evidence="")
        notes.append(
            "The model inferred an unknown object from an unclear shape or movement without identifying an object; the claim was suppressed and sent for manual verification."
        )
        extraction._review_required = True

    # The expected routine case is deliberately narrow. An explicit breach or
    # no-authorisation cue prevents this from overriding contradictory evidence.
    if (expected_routine
            and not access_quote
            and not _find_source_quote(payload, EVIDENCE_MARKERS["no_authorisation"])):
        if extraction.access_attempt.detected:
            extraction.access_attempt = SignalFlag(detected=False, evidence="")
        if extraction.no_authorisation.detected:
            extraction.no_authorisation = SignalFlag(detected=False, evidence="")
        extraction.authorized_activity_confirmed = SignalFlag(
            detected=True, evidence=str(sensor.get("activity_status", "Expected")).strip()
        )

    # Repair an auth quotation only when there is a real source phrase to quote.
    if extraction.authorized_activity_confirmed.detected and not _evidence_supports(
        "authorized_activity_confirmed", extraction.authorized_activity_confirmed.evidence, payload
    ):
        auth_quote = _find_source_quote(payload, AUTHORIZATION_EVIDENCE_MARKERS)
        if auth_quote:
            extraction.authorized_activity_confirmed = SignalFlag(detected=True, evidence=auth_quote)
            notes.append("Authorisation evidence was anchored to an explicit approval/scheduled-task phrase.")
        else:
            extraction.authorized_activity_confirmed = SignalFlag(detected=False, evidence="")
            notes.append(
                "The model's authorised-activity claim lacked an explicit approval/expected-task source phrase; it was suppressed and sent for manual verification."
            )
            extraction._review_required = True

    # Ambiguous low-light movement and lock inspection are not proof of a breach,
    # but they also should not be silently cleared as False Alarm.
    source_text = _normalise(" ".join(_payload_source_values(payload)))
    ambiguous_review_cues = (
        "unclear shape", "dim shape", "shape crosses part of the view",
        "movement of unclear origin", "looks closely at the lock",
        "examines the lock", "inspects the lock", "crouches at the unit lock",
    )
    if any(cue in source_text for cue in ambiguous_review_cues):
        note = "The source contains ambiguous movement or lock-inspection activity without direct evidence of a breach; manual verification is required."
        if note not in notes:
            notes.append(note)
        extraction._review_required = True

    extraction._validation_notes.extend(notes)


def apply_explicit_authorized_entry_rule(
    payload: dict, extraction: SignalExtraction
) -> None:
    """Resolve an explicitly corroborated routine entry before semantic validation.

    Both streams must label the activity as an authorised entry and the sensor
    must mark it Expected. A routine entry is not an attempted breach. This
    override is withheld when the evidence also contains a concrete suspicious
    access action or an explicit no-authorisation indicator.
    """
    camera = payload.get("camera_event", {})
    sensor = payload.get("sensor_event", {})

    camera_activity = _normalise(str(camera.get("detected_activity", "")))
    sensor_activity = _normalise(str(sensor.get("detected_activity", "")))
    sensor_status = _normalise(str(sensor.get("activity_status", "")))

    authorized_labels = ("authorized entry", "authorised entry")
    camera_confirms_entry = any(label in camera_activity for label in authorized_labels)
    sensor_confirms_entry = any(label in sensor_activity for label in authorized_labels)
    expected_status = sensor_status in {"expected", "normal", "authorized", "authorised"}

    if not (camera_confirms_entry and sensor_confirms_entry and expected_status):
        return

    source_text = _normalise(" ".join(str(value) for value in (
        camera.get("detected_activity", ""),
        camera.get("movement_description", ""),
        camera.get("observation", ""),
        sensor.get("detected_activity", ""),
        sensor.get("activity_status", ""),
        sensor.get("observation", ""),
    ) if value))

    suspicious_access_markers = (
        "forced access", "force the door", "prying", "pry", "tries the handle",
        "trying the handle", "tries the door handle", "trying the door handle",
        "tugs the handle", "pulls the handle", "pushes against the door",
        "levers the door", "manipulates the lock", "trying to enter",
        "attempt to enter", "access attempt",
    )
    explicit_no_authorisation = any(
        marker in source_text for marker in EVIDENCE_MARKERS["no_authorisation"]
    )
    suspicious_access_action = any(marker in source_text for marker in suspicious_access_markers)

    # Do not erase contradictory evidence. If there is an explicit suspicious
    # action or no-authorisation indicator, leave the model extraction intact
    # so the normal evidence validator can inspect it.
    if suspicious_access_action or explicit_no_authorisation:
        return

    extraction.access_attempt = SignalFlag(detected=False, evidence="")
    extraction.no_authorisation = SignalFlag(detected=False, evidence="")

    # Use the exact activity label already present in the evidence payload.
    authorized_quote = str(camera.get("detected_activity", "")).strip()
    extraction.authorized_activity_confirmed = SignalFlag(
        detected=True, evidence=authorized_quote
    )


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
        if not _evidence_supports(field, evidence, payload):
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
    system_prompt = """You extract only evidence-supported signals from synthetic self-storage camera and sensor records.
Do NOT classify the incident, calculate a score, determine risk, or select actions. Python applies the approved rules.

For each field:
- Set detected=true only if the supplied camera/sensor fields directly support it.
- When true, evidence must be a short exact quotation copied from one supplied field.
- When false, evidence must be an empty string.
- Presence of a person does not prove lack of authorisation.
- An unexpected sensor status alone does not prove a door opened.
- An unknown shape is not an unattended object unless an object is explicitly described as left behind.
- An object near a door is not access_blocked unless it explicitly blocks access.
- No visible uniform alone does not prove no authorisation; require explicit evidence of no badge, no clearance, no authorisation, or no access record.
- Authorized activity requires an explicit approval/expected-task signal. A routine activity label (Cleaning, Stock handling, or Routine inspection) is confirmed as authorised only when both camera and sensor report the same activity and sensor status is exactly "Expected".
- An explicit "Authorized entry" label corroborated by both camera and sensor, with sensor status "Expected", is a routine entry, not an access_attempt.
- A person walking through an entry point normally is not an access_attempt. That signal requires an actual attempted breach or suspicious manipulation, such as pushing repeatedly against the unit door, levering the unit door with a tool, prying, tugging a handle, or manipulating a lock. Merely looking closely at or inspecting a lock is not an access_attempt.
- A shape, shadow, unclear movement, or low-light silhouette is not an unknown_object_present signal unless an object/item/package is explicitly identified as unknown or unidentified.
- Sudden movement alone is not impact_or_vibration. Require a direct impact, vibration, strike, or an observed object landing/hitting the floor.
- Do not use or infer dataset status, severity, event category, or event type labels.
Return every required field using the supplied JSON schema."""

    response = chat_completion_with_retry(
        client,
        model=get_model_name(),
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "Extract signal flags from this evidence JSON:\n"
                + json.dumps(payload, ensure_ascii=False, indent=2),
            },
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "signal_extraction",
                "strict": True,
                "schema": SIGNAL_GROQ_STRICT_SCHEMA,
            },
        },
        temperature=0,
    )

    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError):
        # Compatibility for existing Gemini-style test doubles only.
        content = getattr(response, "text", None)
    if not content:
        raise ValueError("Groq returned an empty Structured Output response.")
    try:
        extraction = SignalExtraction.model_validate_json(content)
    except ValidationError as exc:
        raise ValueError(f"Groq returned invalid structured output: {exc}") from exc
    apply_evidence_grounding_rules(payload, extraction)
    apply_explicit_authorized_entry_rule(payload, extraction)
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
    """OpenAI-compatible function tool declarations for Groq Chat Completions."""
    return [
        {
            "type": "function",
            "function": {
                "name": "record_incident",
                "description": "Record the already validated incident decision in the local database.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "incident_id": {"type": "string"},
                        "classification": {"type": "string"},
                        "threat_score": {"type": "integer"},
                        "risk_level": {"type": "string", "enum": ["Low", "Medium", "High"]},
                    },
                    "required": ["incident_id", "classification", "threat_score", "risk_level"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "notify_facility_manager",
                "description": "Create a local notification outbox entry after human approval; no external message is sent.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "incident_id": {"type": "string"},
                        "priority": {"type": "string", "enum": ["normal", "urgent"]},
                    },
                    "required": ["incident_id", "priority"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "log_security_event",
                "description": "Record a False Alarm event locally without notifying the manager.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "incident_id": {"type": "string"},
                        "summary": {"type": "string"},
                    },
                    "required": ["incident_id", "summary"],
                    "additionalProperties": False,
                },
            },
        },
    ]


def request_function_calls(client: Any, decision: dict) -> list[dict]:
    policy = """Select function calls according to this exact routing table:
1. Forced Entry: record_incident and notify_facility_manager(priority=urgent).
2. Verification Required with score >= 71: record_incident and notify_facility_manager(priority=urgent).
3. Verification Required with score <= 70: record_incident and notify_facility_manager(priority=normal).
4. Obstruction with score >= 71: record_incident and notify_facility_manager(priority=urgent).
5. Obstruction with score <= 70: record_incident and notify_facility_manager(priority=normal).
6. False Alarm: log_security_event only.
Use the decision fields exactly for incident_id, classification, threat_score, and risk_level.
Do not call any function that is not required by the routing table.
Return function tool calls only."""

    response = chat_completion_with_retry(
        client,
        model=get_model_name(),
        messages=[
            {"role": "system", "content": policy},
            {
                "role": "user",
                "content": "Validated decision JSON:\n"
                + json.dumps(decision, ensure_ascii=False, indent=2),
            },
        ],
        tools=build_function_tools(),
        tool_choice="required",
        parallel_tool_calls=True,
        temperature=0,
    )

    calls: list[dict] = []
    try:
        tool_calls = response.choices[0].message.tool_calls or []
        for tool_call in tool_calls:
            function = getattr(tool_call, "function", None)
            name = getattr(function, "name", None)
            raw_args = getattr(function, "arguments", None)
            if not name or raw_args is None:
                continue
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Groq returned invalid JSON arguments for {name}.") from exc
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                raise ValueError(f"Groq returned an unsupported argument format for {name}.")
            if not isinstance(args, dict):
                raise ValueError(f"Groq arguments for {name} must be a JSON object.")
            calls.append({"name": name, "args": args})
        return calls
    except (AttributeError, IndexError, TypeError):
        # Compatibility for existing Gemini-style test doubles only.
        for candidate in getattr(response, "candidates", None) or []:
            content = getattr(candidate, "content", None)
            for part in getattr(content, "parts", None) or []:
                function_call = getattr(part, "function_call", None)
                name = getattr(function_call, "name", None) if function_call else None
                raw_args = getattr(function_call, "args", {}) if function_call else {}
                if name:
                    calls.append({"name": name, "args": dict(raw_args or {})})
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
                    # The model may phrase the event summary differently. Its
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
    if extraction._review_required:
        classification = None
        verification_required = True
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
        "signal_validation_notes": list(extraction._validation_notes),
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
        result["groq_function_calls"] = actual_calls
        result["function_call_validation"] = "Passed" if matched else "Failed - routing table retained"
        result["function_call_mismatch"] = not matched
    except Exception as exc:
        result["groq_function_calls"] = []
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
    parser = argparse.ArgumentParser(description="Groq-powered Phase 2 batch triage.")
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Prompt for human approval of each incident's deterministic local actions.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N records (useful for a small smoke test).",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Retry only records marked as processing errors in the existing decision_results_groq.json.",
    )
    args = parser.parse_args(argv)

    load_dotenv(BASE_DIR / ".env", override=False)
    global MIN_API_INTERVAL_SECONDS, MAX_API_RETRIES
    try:
        MIN_API_INTERVAL_SECONDS = max(
            0.0, float(os.getenv("GROQ_MIN_REQUEST_INTERVAL_SECONDS", "6.2"))
        )
        MAX_API_RETRIES = max(0, int(os.getenv("GROQ_MAX_RETRIES", "4")))
    except ValueError:
        print(
            "ERROR: GROQ_MIN_REQUEST_INTERVAL_SECONDS must be numeric and "
            "GROQ_MAX_RETRIES must be an integer.",
            file=sys.stderr,
        )
        return 2
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("ERROR: GROQ_API_KEY is missing from the project .env file.", file=sys.stderr)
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

    previous_by_id: dict[str, dict] = {}
    if args.retry_errors:
        if not OUTPUT_JSON.exists():
            print(
                "ERROR: decision_results_groq.json does not exist; run a normal batch first.",
                file=sys.stderr,
            )
            return 2
        try:
            previous_data = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
            if not isinstance(previous_data, list):
                raise ValueError("Existing decision_results_groq.json is not a JSON list.")
            previous_by_id = {
                str(item.get("incident_id")): item
                for item in previous_data
                if isinstance(item, dict) and item.get("incident_id") is not None
            }
        except Exception as exc:
            print(f"ERROR reading previous results: {exc}", file=sys.stderr)
            return 2

        records_to_process = [
            record for record in records
            if "processing_error" in previous_by_id.get(str(record.get("incident_id")), {})
        ]
        if not records_to_process:
            print("No records with processing errors were found in decision_results_groq.json.")
            return 0
    else:
        records_to_process = records

    try:
        from groq import Groq
        client = Groq(api_key=api_key)
    except ImportError:
        print(
            "ERROR: Groq SDK is not installed. Run: "
            ".\\venv\\Scripts\\python.exe -m pip install groq",
            file=sys.stderr,
        )
        return 2
    except Exception as exc:
        print(f"ERROR initializing Groq client: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    init_database()
    results_by_id = dict(previous_by_id) if args.retry_errors else {}

    print(f"Dataset: {dataset_path}")
    print(f"Provider: Groq")
    print(f"Model: {get_model_name()}")
    print(f"Records in dataset: {len(records)}")
    print(f"Records to process: {len(records_to_process)}")
    print(f"Minimum API request interval: {MIN_API_INTERVAL_SECONDS:.1f}s")
    print(f"Maximum retries per transient API error: {MAX_API_RETRIES}")
    print(
        "Human approval: enabled (interactive)"
        if args.approve
        else "Human approval: not requested; actions will remain pending"
    )

    for index, record in enumerate(records_to_process, start=1):
        incident_id = str(record.get("incident_id", f"INVALID-{index}"))
        try:
            incident, result, actions = evaluate_one(client, record)
            if args.approve:
                print(f"\n[{index}/{len(records_to_process)}] {incident_id}")
                print(
                    f"Decision: {result['classification'] or 'Verification Required'} | "
                    f"Score: {result['threat_score']}/100 | {result['risk_level']}"
                )
                print(f"Routing-table actions: {json.dumps(actions, ensure_ascii=False)}")
                print("Groq function-call check:", result["function_call_validation"])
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
            results_by_id[incident_id] = result
            print(
                f"[{index}/{len(records_to_process)}] {incident_id}: "
                f"{result['threat_score']}/100 | {result['risk_level']} | "
                f"{result['classification'] or 'Verification Required'} | "
                f"Function calls: {result['function_call_validation']}"
            )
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
            results_by_id[incident_id] = failure
            print(
                f"[{index}/{len(records_to_process)}] {incident_id}: "
                f"ERROR - {failure['processing_error']}",
                file=sys.stderr,
            )

        # Keep the output complete and in source-dataset order during a retry run.
        ordered_results = [
            results_by_id[str(item.get("incident_id"))]
            for item in records
            if str(item.get("incident_id")) in results_by_id
        ]
        write_outputs(ordered_results)

    final_results = [
        results_by_id[str(item.get("incident_id"))]
        for item in records
        if str(item.get("incident_id")) in results_by_id
    ]
    completed_results = [
        item for item in final_results if "processing_error" not in item
    ]
    errors = sum("processing_error" in item for item in final_results)
    mismatches = sum(bool(item.get("function_call_mismatch")) for item in completed_results)

    counts: dict[str, int] = {}
    for item in completed_results:
        label = item.get("classification") or "Verification Required"
        counts[label] = counts.get(label, 0) + 1

    print("\n========== BATCH SUMMARY ==========")
    print(f"Results represented in output: {len(final_results)}/{len(records)}")
    print(f"Completed decisions: {len(completed_results)}")
    print(f"Processing errors: {errors}")
    print(f"Classification counts (completed decisions only): {counts}")
    print(f"Groq function-call mismatches: {mismatches}")
    print(f"JSON output: {OUTPUT_JSON}")
    print(f"CSV output: {OUTPUT_CSV}")
    print(f"SQLite database: {DB_FILE}")

    if errors:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
