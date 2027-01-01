import json
import random
import re
import sys
import uuid
from collections import Counter
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path

FIELDS = ("event_id", "incident_id", "storage_unit_id", "location", "source",
          "event_type", "timestamp", "description", "status", "risk_level")
CONFIG_PATH = Path(__file__).resolve().parent / "config" / "config.json"
_config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
_rules = _config["VALIDATION_RULES"]

EXPECTED = _rules["EXPECTED"]
RISKS = set(_rules["RISKS"])
UNIT_PATTERN = re.compile(r"A(10[1-9]|1[1-4]\d|150)")
NEAR_REPEAT = timedelta(seconds=_rules["NEAR_REPEAT_SECONDS"])
ID_PATTERNS = {"event_id": re.compile(r"EVT-GAIS-[0-9A-F]{12}"),
               "incident_id": re.compile(r"INC-GAIS-[0-9A-F]{12}")}
AREAS = set(_rules["AREAS"])
TIMEZONE_OFFSET = timedelta(minutes=_rules["TIMEZONE_OFFSET_MINUTES"])
MAX_INCIDENT_SPAN = timedelta(minutes=_rules["MAX_INCIDENT_SPAN_MINUTES"])
MAX_CORRELATION_GAP = timedelta(seconds=_rules["MAX_CORRELATION_GAP_SECONDS"])
SIMILAR_TEXT = _rules["SIMILAR_TEXT"]
OUTPUT_PATH = Path(__file__).resolve().parent / "generated_events.json"

EVENT_TYPES = {source: set(types) for source, types in _config["EVENT_TYPES"].items()}

TEMPLATES = {name: [tuple(step) for step in steps]
             for name, steps in _config["TEMPLATES"].items()}

PLAN = [tuple(entry) for entry in _config["PLAN"]]


def make_id(prefix, *parts):
    """Build a reproducible ID from content, not list position."""
    token = uuid.uuid5(uuid.NAMESPACE_URL, "|".join(parts)).hex[:12].upper()
    return f"{prefix}-GAIS-{token}"


def generate_events():
    events = []
    for name, unit, start in PLAN:
        incident_id = make_id("INC", name, unit, start)
        for offset, source, event_type, area, status, risk, text in TEMPLATES[name]:
            when = datetime.fromisoformat(start) + timedelta(seconds=offset)
            stamp = when.isoformat()
            events.append({
                "event_id": make_id("EVT", unit, source, event_type, stamp),
                "incident_id": incident_id,
                "storage_unit_id": unit,
                "location": f"Storage Unit {unit} - {area}",
                "source": source,
                "event_type": event_type,
                "timestamp": stamp,
                "description": text.format(unit=unit),
                "status": status,
                "risk_level": risk,
            })
    return events


def parse_time(value):
    """Return an aware datetime, or None if invalid or lacking a timezone."""
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else None


def duplicates(values):
    return [value for value, count in Counter(values).items() if count > 1]


def check_records(events):
    """Per-record checks: fields, unit, location, timestamp, allowed values."""
    errors = []
    for number, event in enumerate(events, 1):
        missing = [f for f in FIELDS
                   if not isinstance(event.get(f), str) or not event[f].strip()]
        if missing:
            errors.append(f"record {number}: missing fields {missing}")
            continue
        extra = sorted(set(event) - set(FIELDS))
        if extra:
            errors.append(f"record {number}: unexpected fields {extra}")
        unit = event["storage_unit_id"]
        when = parse_time(event["timestamp"])
        prefix = f"Storage Unit {unit} - "
        checks = [
            *((pattern.fullmatch(event[field]), f"invalid {field}")
              for field, pattern in ID_PATTERNS.items()),
            (UNIT_PATTERN.fullmatch(unit), "invalid storage unit ID"),
            (event["location"].startswith(prefix)
             and event["location"][len(prefix):] in AREAS,
             "location does not match unit or known area"),
            (when, "invalid timestamp"),
            (not when or when.utcoffset() == TIMEZONE_OFFSET,
             "timezone is not +05:30"),
            (event["source"] in EVENT_TYPES, "unsupported source"),
            (event["event_type"] in EVENT_TYPES.get(event["source"], ()),
             "event type does not belong to source"),
            (event["status"] in EXPECTED, "invalid status"),
            (event["risk_level"] in RISKS, "invalid risk level"),
        ]
        errors += [f"record {number}: {message}" for ok, message in checks if not ok]
    return errors


def check_uniqueness(events):
    """Duplicate IDs, records, relationships, descriptions and signatures."""
    keys = {
        "duplicate event ID": lambda e: e.get("event_id"),
        "exact duplicate record": lambda e: json.dumps(e, sort_keys=True),
        "duplicate incident relationship":
            lambda e: (e.get("incident_id"), e.get("event_id")),
        "repeated description":
            lambda e: str(e.get("description", "")).strip().lower(),
        "same source/unit/type/time": lambda e: (
            e.get("source"), e.get("storage_unit_id"), e.get("event_type"),
            parse_time(e.get("timestamp")) or e.get("timestamp")),
        "identical content under different IDs": lambda e: json.dumps(
            {k: v for k, v in e.items() if k != "event_id"}, sort_keys=True),
    }
    return [f"{label}: {value}" for label, key in keys.items()
            for value in duplicates(key(e) for e in events)]


def check_incidents(events):
    """One storage unit per incident, listed in chronological order."""
    errors, groups = [], {}
    for event in events:
        groups.setdefault(event.get("incident_id"), []).append(event)
    for incident_id, items in groups.items():
        if len({e.get("storage_unit_id") for e in items}) > 1:
            errors.append(f"{incident_id}: mixed storage units")
        times = [t for t in (parse_time(e.get("timestamp")) for e in items) if t]
        if times != sorted(times):
            errors.append(f"{incident_id}: events out of order")
        if times and max(times) - min(times) > MAX_INCIDENT_SPAN:
            errors.append(f"{incident_id}: span too long, possibly merged incidents")
        cameras = [parse_time(e.get("timestamp")) for e in items
                   if e.get("source") == "camera"]
        sensors = [parse_time(e.get("timestamp")) for e in items
                   if e.get("source") != "camera"]
        if cameras and sensors and not any(
                c and s and abs(c - s) <= MAX_CORRELATION_GAP
                for c in cameras for s in sensors):
            errors.append(f"{incident_id}: camera and sensor times too far apart")
        areas = {e.get("location") for e in items}
        if len(areas) > 1:
            errors.append(f"{incident_id}: conflicting locations")
    kinds = [{e.get("source") == "camera" for e in items} for items in groups.values()]
    if not any(len(k) == 2 for k in kinds):
        errors.append("no correlated camera and sensor incident")
    if not any(len(items) == 1 for items in groups.values()):
        errors.append("no single-event incident")
    return errors


def flag_near_repeats(events):
    """Same source, unit and type within 60 s. For review only, never removed."""
    flags = []
    for i, first in enumerate(events):
        for second in events[i + 1:]:
            same = all(first.get(f) == second.get(f)
                       for f in ("source", "storage_unit_id", "event_type"))
            a, b = parse_time(first.get("timestamp")), parse_time(second.get("timestamp"))
            if same and a and b and timedelta(0) < abs(b - a) <= NEAR_REPEAT:
                flags.append(f"{first.get('event_id')} and {second.get('event_id')}")
    return flags


def flag_similar_descriptions(events):
    """Wording that matches once unit IDs and numbers are masked. Review only."""
    def mask(event):
        text = re.sub(r"A1\d\d|\d+(\.\d+)?", "#", str(event.get("description", "")))
        return " ".join(text.lower().split())

    return [f"{a.get('event_id')} and {b.get('event_id')}"
            for i, a in enumerate(events) for b in events[i + 1:]
            if SequenceMatcher(None, mask(a), mask(b), autojunk=False).ratio()
            >= SIMILAR_TEXT]


def validate(events):
    if not isinstance(events, list) or not all(isinstance(e, dict) for e in events):
        return ["events must be a list of objects"]
    errors = check_records(events)
    if any(not isinstance(e.get(f), str) for e in events for f in FIELDS):
        return errors 
    errors += check_uniqueness(events) + check_incidents(events)
    if len(events) != 20:
        errors.append(f"expected 20 records, got {len(events)}")
    counts = Counter(e.get("status") for e in events)
    if counts != Counter(EXPECTED):
        errors.append(f"wrong status distribution: {dict(counts)}")
    return errors



TESTING_CONFIG_PATH = CONFIG_PATH.with_name("testing_config.json")
TESTING_OUTPUT_PATH = OUTPUT_PATH.with_name("testing_data.json")
LABEL_FIELDS = ("status", "severity", "event_category")
SCHEMA = {
    "event_id": int, "incident_id": str, "storage_unit_id": str,
    "location": {"building_name": str, "floor_number": int, "zone": str,
                 "aisle": str, "specific_location": str},
    "timestamp": str, "device_id": str,
    "camera_event_id": str, "camera_id": str, "camera_detected_activity": str,
    "camera_detection": str, "camera_movement_description": str,
    "camera_observation": str,
    "sensor_event_id": str, "sensor_id": str, "sensor_detected_activity": str,
    "sensor_motion_detected": bool, "sensor_activity_status": str,
    "sensor_observation": str,
    "event_category": str, "event_type": str, "activity_description": str,
    "severity": str, "status": str,
}
RECORD_ID_PREFIXES = {"incident_id": "INC", "camera_event_id": "CEV",
                      "sensor_event_id": "SEV"}


def record_id(field, event_id):
    """Reproducible ID derived from the record's event_id."""
    return f"{RECORD_ID_PREFIXES[field]}-{event_id:04d}"


def storage_location(storage_id):
    """The same storage unit always gets the same location."""
    index = int(storage_id[-3:]) - 101
    zone, aisle = "ABCDE"[index // 10], f"Aisle {index % 10 // 2 + 1}"
    return {"building_name": None, "floor_number": index // 25 + 1,
            "zone": f"Zone {zone}", "aisle": aisle,
            "specific_location": f"Storage unit {storage_id}, {aisle}"}


def generate_testing_data(config):
    rng = random.Random(config["SEED"])
    chosen = []
    for status, count in config["COUNTS"].items():
        options = [t for t in config["TEMPLATES"] if t["status"] == status]
        chosen += [options[i % len(options)] for i in range(count)]
    rng.shuffle(chosen)
    storage_ids = [f"STO-A{number}" for number in range(101, 151)]
    start = datetime.fromisoformat(config["START_DATE"] + "T00:00:00+05:30")
    records = []
    for index, template in enumerate(chosen):
        storage_id = storage_ids[index % len(storage_ids)]
        unit = storage_id.removeprefix("STO-")  # used in device IDs
        when = start + timedelta(days=index, hours=template["hour"],
                                 minutes=rng.randrange(60))
        where = storage_location(storage_id)
        where["building_name"] = config["BUILDING_NAME"]
        place = f"at unit {storage_id} ({where['zone']}, {where['aisle']})"
        activity = template["detected_activity"]
        event_id = config["FIRST_EVENT_NUMBER"] + index
        records.append({
            "event_id": event_id,
            "incident_id": record_id("incident_id", event_id),
            "storage_unit_id": storage_id,
            "location": where,
            "timestamp": when.isoformat(),
            "device_id": f"DEV-{unit}",
            "camera_event_id": record_id("camera_event_id", event_id),
            "camera_id": f"CAM-{unit}",
            "camera_detected_activity": activity,
            "camera_detection": template["detection"],
            "camera_movement_description": template["movement_description"],
            "camera_observation": f"{template['camera_observation']} {place}.",
            "sensor_event_id": record_id("sensor_event_id", event_id),
            "sensor_id": f"SEN-{unit}",
            "sensor_detected_activity": activity,
            "sensor_motion_detected": template["detection"] != "None",
            "sensor_activity_status": template["activity_status"],
            "sensor_observation": f"{template['sensor_observation']} {place}.",
            "event_category": template["event_category"],
            "event_type": template["event_type"],
            "activity_description": template["activity_description"],
            "severity": template["severity"],
            "status": template["status"],
        })
    return records


def check_schema(value, schema, path):
    """Exact field names and types, including nested objects."""
    if isinstance(schema, dict):
        if not isinstance(value, dict) or set(value) != set(schema):
            return [f"{path}: fields do not match schema"]
        return [e for key, sub in schema.items()
                for e in check_schema(value[key], sub, f"{path}.{key}")]
    if type(value) is not schema or (schema is str and not value.strip()):
        return [f"{path}: expected non-empty {schema.__name__}"]
    return []


def validate_testing_data(records, config):
    errors = [e for i, r in enumerate(records) for e in check_schema(r, SCHEMA, f"record {i + 1}")]
    if errors:
        return errors
    first = config["FIRST_EVENT_NUMBER"]
    if [r["event_id"] for r in records] != list(range(first, first + config["TOTAL"])):
        errors.append("event IDs are not the expected unique, ordered range")
    if Counter(r["status"] for r in records) != Counter(config["COUNTS"]):
        errors.append("wrong status distribution")
    if [r["storage_unit_id"] for r in records] != [f"STO-A{101 + i}" for i in range(len(records))]:
        errors.append("storage IDs are not sequential from STO-A101")
    for field in RECORD_ID_PREFIXES:
        if duplicates(r[field] for r in records):
            errors.append(f"duplicate {field}")
    for r in records:
        storage_id = r["storage_unit_id"]
        unit = storage_id.removeprefix("STO-")
        when = parse_time(r["timestamp"])
        checks = [
            *((r[field] == record_id(field, r["event_id"]),
             f"{field} does not match event_id") for field in RECORD_ID_PREFIXES),
            (storage_id == f"STO-{unit}" and UNIT_PATTERN.fullmatch(unit), "invalid storage ID"),
            (storage_id in r["location"]["specific_location"], "location mismatch"),
            (r["camera_id"] == f"CAM-{unit}" and r["sensor_id"] == f"SEN-{unit}"
             and r["device_id"] == f"DEV-{unit}", "device ID mismatch"),
            (r["camera_detected_activity"] == r["sensor_detected_activity"], "activity mismatch"),
            (r["sensor_motion_detected"] == (r["camera_detection"] != "None"), "motion mismatch"),
            (when and when.utcoffset() == TIMEZONE_OFFSET, "invalid timestamp"),
            (r["severity"] in RISKS, "invalid severity"),
            (r["status"] in EXPECTED, "invalid status"),
        ]
        errors += [f"{r['event_id']}: {message}" for ok, message in checks if not ok]
    if len({json.dumps({k: v for k, v in r.items() if k != "event_id" and k not in RECORD_ID_PREFIXES},
                       sort_keys=True) for r in records}) != len(records):
        errors.append("records with identical content")
    return errors


def main():
    if "--legacy" in sys.argv[1:]:
        return legacy_main()
    config = json.loads(TESTING_CONFIG_PATH.read_text(encoding="utf-8"))
    records = generate_testing_data(config)
    errors = validate_testing_data(records, config)
    if errors:
        sys.exit("Validation failed:\n" + "\n".join(errors))
    if "--blind" in sys.argv[1:]:
        records = [{k: v for k, v in r.items() if k not in LABEL_FIELDS} for r in records]
    TESTING_OUTPUT_PATH.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"Success: {len(records)} records saved to {TESTING_OUTPUT_PATH}")


def legacy_main():
    events = generate_events()
    errors = validate(events)
    if errors:
        sys.exit("Validation failed:\n" + "\n".join(errors))
    output = events
    if "--blind" in sys.argv[1:]:
        output = [{k: v for k, v in e.items() if k not in ("status", "risk_level")}
                  for e in events]
    text = json.dumps(output, indent=2, allow_nan=False)
    if json.loads(text) != output:
        sys.exit("Validation failed: JSON round trip changed the data")
    OUTPUT_PATH.write_text(text + "\n", encoding="utf-8")
    print(f"Success: {len(output)} events saved to {OUTPUT_PATH}")
    print(f"Valid: {len(events)} records, "
          f"{dict(Counter(e['status'] for e in events))}, "
          f"{len({e['incident_id'] for e in events})} incidents", file=sys.stderr)
    for flag in flag_near_repeats(events):
        print(f"Review (kept): possible repeat {flag}", file=sys.stderr)
    for flag in flag_similar_descriptions(events):
        print(f"Review (kept): similar description {flag}", file=sys.stderr)


if __name__ == "__main__":
    main()