import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import main


def flag(value=False, evidence=""):
    return main.SignalFlag(detected=value, evidence=evidence)


def extraction(**overrides):
    values = {name: flag() for name in main.MODEL_SIGNAL_FIELDS}
    for name, value in overrides.items():
        values[name] = value if isinstance(value, main.SignalFlag) else flag(*value)
    return main.SignalExtraction(**values)


def sample_record():
    return {
        "event_id": 999,
        "incident_id": "INC-0999",
        "storage_unit_id": "STO-A149",
        "location": {
            "building_name": "Warehouse A", "floor_number": 2,
            "zone": "Zone E", "aisle": "Aisle 5",
            "specific_location": "Storage unit STO-A149, Aisle 5",
        },
        "timestamp": "2026-12-20T10:30:00+05:30",
        "device_id": "DEV-A149",
        "camera_event_id": "CEV-0999",
        "camera_id": "CAM-A149",
        "camera_detected_activity": "Person detected",
        "camera_detection": "Person",
        "camera_movement_description": "A person pushes the door.",
        "camera_observation": "A person tries the door handle.",
        "sensor_event_id": "SEV-0999",
        "sensor_id": "SEN-A149",
        "sensor_detected_activity": "Door event",
        "sensor_motion_detected": True,
        "sensor_activity_status": "Unexpected",
        "sensor_observation": "A strong vibration registers at the door.",
        "event_category": "Security",
        "event_type": "test_label_should_not_be_sent",
        "activity_description": "This is a dataset summary label.",
        "severity": "High",
        "status": "Abnormal",
    }


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.incident = main.adapt_dataset_event(sample_record())

    def test_spec_example_scores_90(self):
        signals = extraction(
            door_opened_unexpectedly=(True, "An unexpected door opening is recorded."),
            impact_or_vibration=(True, "A strong vibration registers at the door."),
            no_authorisation=(True, "No access record is available."),
        )
        score, _ = main.calculate_threat_score(self.incident, signals)
        self.assertEqual(score, 90)

    def test_score_is_capped_at_100(self):
        signals = extraction(**{
            name: (True, "supported evidence")
            for name in main.MODEL_SIGNAL_FIELDS
        })
        score, _ = main.calculate_threat_score(self.incident, signals)
        self.assertEqual(score, 100)

    def test_authorised_activity_override_is_10(self):
        signals = extraction(
            authorized_activity_confirmed=(True, "A uniformed staff member enters."),
            loitering_or_repeated=(True, "A person returns repeatedly."),
        )
        score, _ = main.calculate_threat_score(self.incident, signals)
        self.assertEqual(score, 10)

    def test_authorised_activity_does_not_override_critical_signals(self):
        signals = extraction(
            authorized_activity_confirmed=(True, "A uniformed staff member enters."),
            access_attempt=(True, "A person tries the door handle."),
        )
        score, _ = main.calculate_threat_score(self.incident, signals)
        self.assertEqual(score, 40)

    def test_risk_boundaries(self):
        self.assertEqual(main.risk_level_for(0), "Low")
        self.assertEqual(main.risk_level_for(30), "Low")
        self.assertEqual(main.risk_level_for(31), "Medium")
        self.assertEqual(main.risk_level_for(70), "Medium")
        self.assertEqual(main.risk_level_for(71), "High")
        self.assertEqual(main.risk_level_for(100), "High")

    def test_invalid_score_rejected(self):
        for value in (-1, 101, 5.5, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    main.risk_level_for(value)

    def test_after_hours_determined_by_python(self):
        self.assertTrue(main.after_hours_flag("2026-12-20T07:59:00+05:30").detected)
        self.assertFalse(main.after_hours_flag("2026-12-20T08:00:00+05:30").detected)
        self.assertFalse(main.after_hours_flag("2026-12-20T17:00:00+05:30").detected)
        self.assertTrue(main.after_hours_flag("2026-12-20T17:01:00+05:30").detected)


class ClassificationAndRoutingTests(unittest.TestCase):
    def setUp(self):
        self.incident = main.adapt_dataset_event(sample_record())


    def test_evaluate_one_with_mocked_gemini_runs_structured_and_function_calls(self):
        from types import SimpleNamespace

        class FakeModels:
            def generate_content(self, **kwargs):
                config = kwargs.get("config", {})
                if "response_schema" in config:
                    response = extraction().model_dump_json()
                    return SimpleNamespace(text=response)
                call = SimpleNamespace(
                    name="log_security_event",
                    args={"incident_id": "INC-0999", "summary": "False Alarm event recorded; threat score 10."},
                )
                part = SimpleNamespace(function_call=call)
                content = SimpleNamespace(parts=[part])
                candidate = SimpleNamespace(content=content)
                return SimpleNamespace(candidates=[candidate])

        class FakeClient:
            models = FakeModels()

        record = sample_record()
        incident, result, actions = main.evaluate_one(FakeClient(), record)
        self.assertEqual(result["classification"], "False Alarm")
        self.assertEqual(result["threat_score"], 10)
        self.assertEqual(result["function_call_validation"], "Passed")
        self.assertEqual(actions[0]["name"], "log_security_event")

    def test_false_alarm(self):
        signals = extraction()
        result = main.classify_incident(self.incident, signals, 10, [])
        self.assertEqual(result, ("False Alarm", False))

    def test_obstruction(self):
        signals = extraction(access_blocked=(True, "The pallet blocks access to the unit."))
        result = main.classify_incident(self.incident, signals, 40, [])
        self.assertEqual(result, ("Obstruction", False))

    def test_forced_entry_requires_access_and_no_authorisation_and_71(self):
        signals = extraction(
            access_attempt=(True, "A person tries the door handle."),
            no_authorisation=(True, "No access record is available."),
        )
        self.assertEqual(main.classify_incident(self.incident, signals, 71, []), ("Forced Entry", False))
        self.assertEqual(main.classify_incident(self.incident, signals, 70, []), (None, True))

    def test_forced_entry_requires_no_authorisation(self):
        signals = extraction(access_attempt=(True, "A person tries the door handle."))
        self.assertEqual(main.classify_incident(self.incident, signals, 80, []), (None, True))

    def test_correlation_failure_requires_verification(self):
        self.assertEqual(
            main.classify_incident(self.incident, extraction(), 10, ["ID mismatch"]),
            (None, True),
        )

    def test_safety_distress_requires_verification(self):
        incident = main.adapt_dataset_event(sample_record())
        incident["camera_event"]["detected_activity"] = "Person fall"
        incident["camera_event"]["observation"] = "A person is lying on the floor."
        result = main.classify_incident(incident, extraction(), 10, [])
        self.assertEqual(result, (None, True))

    def test_false_alarm_routes_to_log_only(self):
        actions = main.route_actions("INC-0001", "False Alarm", 10, False)
        self.assertEqual([a["name"] for a in actions], ["log_security_event"])

    def test_verification_high_routes_urgent(self):
        actions = main.route_actions("INC-0001", None, 71, True)
        self.assertEqual([a["name"] for a in actions],
                         ["record_incident", "notify_facility_manager"])
        self.assertEqual(actions[1]["args"]["priority"], "urgent")

    def test_verification_medium_routes_normal(self):
        actions = main.route_actions("INC-0001", None, 65, True)
        self.assertEqual(actions[1]["args"]["priority"], "normal")

    def test_function_call_comparison_is_order_independent(self):
        expected = [
            {"name": "record_incident", "args": {"incident_id": "I1", "threat_score": 70}},
            {"name": "notify_facility_manager", "args": {"incident_id": "I1", "priority": "normal"}},
        ]
        actual = list(reversed(expected))
        self.assertTrue(main.function_calls_match(actual, expected))
        self.assertFalse(main.function_calls_match(actual[:1], expected))


class GeminiSchemaCompatibilityTests(unittest.TestCase):
    def test_pydantic_response_schema_omits_unsupported_additional_properties(self):
        schema = main.SignalExtraction.model_json_schema()

        def find_unsupported(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if key in {"additionalProperties", "additional_properties"}:
                        return True
                    if find_unsupported(child):
                        return True
            elif isinstance(value, list):
                return any(find_unsupported(item) for item in value)
            return False

        self.assertFalse(find_unsupported(schema))


class GeminiSchemaCompatibilityTests(unittest.TestCase):
    def test_manual_gemini_schema_omits_unsupported_additional_properties(self):
        schema = main.SIGNAL_RESPONSE_SCHEMA

        def contains_unsupported(value):
            if isinstance(value, dict):
                if any(key in value for key in ("additionalProperties", "additional_properties")):
                    return True
                return any(contains_unsupported(child) for child in value.values())
            if isinstance(value, list):
                return any(contains_unsupported(child) for child in value)
            return False

        self.assertFalse(contains_unsupported(schema))
        self.assertEqual(set(schema["required"]), set(main.MODEL_SIGNAL_FIELDS))
        for field in main.MODEL_SIGNAL_FIELDS:
            self.assertEqual(
                schema["properties"][field]["required"],
                ["detected", "evidence"],
            )


class DatasetAdapterTests(unittest.TestCase):
    def test_flat_schema_uses_real_ids_and_location(self):
        incident = main.adapt_dataset_event(sample_record())
        self.assertEqual(incident["incident_id"], "INC-0999")
        self.assertEqual(incident["camera_event"]["camera_event_id"], "CEV-0999")
        self.assertEqual(incident["sensor_event"]["sensor_event_id"], "SEV-0999")
        self.assertIn("Warehouse A", incident["location"])
        self.assertEqual(main.check_correlation(incident), [])

    def test_single_parent_timestamp_is_reported_as_assumption(self):
        incident = main.adapt_dataset_event(sample_record())
        self.assertEqual(incident["time_correlation_basis"], "shared_parent_timestamp_assumption")

    def test_independent_timestamps_over_60_seconds_fail(self):
        record = sample_record()
        record["camera_timestamp"] = "2026-12-20T10:30:00+05:30"
        record["sensor_timestamp"] = "2026-12-20T10:31:01+05:30"
        incident = main.adapt_dataset_event(record)
        reasons = main.check_correlation(incident)
        self.assertTrue(any("61.0 seconds" in reason for reason in reasons))

    def test_labels_are_not_in_gemini_evidence_payload(self):
        incident = main.adapt_dataset_event(sample_record())
        payload = main.evidence_payload(incident)
        serialized = str(payload)
        for forbidden in ("test_label_should_not_be_sent", "Abnormal", "High", "Security"):
            self.assertNotIn(forbidden, serialized)
        self.assertEqual(incident["reference_labels"]["status"], "Abnormal")

    def test_missing_id_is_rejected(self):
        record = sample_record()
        record.pop("camera_event_id")
        with self.assertRaises(ValueError):
            main.adapt_dataset_event(record)


    def test_door_handle_mention_alone_is_not_an_access_attempt(self):
        payload = main.evidence_payload(main.adapt_dataset_event(sample_record()))
        signals = extraction(access_attempt=(True, "The door handle is visible."))
        with self.assertRaises(ValueError):
            main.validate_evidence(payload, signals)

    def test_unexpected_status_alone_cannot_prove_no_authorisation(self):
        payload = main.evidence_payload(main.adapt_dataset_event(sample_record()))
        signals = extraction(no_authorisation=(True, "Unexpected"))
        with self.assertRaises(ValueError):
            main.validate_evidence(payload, signals)

    def test_valid_false_signal_must_have_empty_evidence(self):
        payload = main.evidence_payload(main.adapt_dataset_event(sample_record()))
        signals = extraction(access_attempt=(False, "door handle"))
        with self.assertRaises(ValueError):
            main.validate_evidence(payload, signals)

    def test_identifier_cannot_be_used_as_signal_evidence(self):
        incident = main.adapt_dataset_event(sample_record())
        payload = main.evidence_payload(incident)
        signals = extraction(access_attempt=(True, incident["camera_event"]["camera_event_id"]))
        with self.assertRaises(ValueError):
            main.validate_evidence(payload, signals)

    def test_actual_generated_dataset_maps_all_twenty_when_present(self):
        dataset_path = PROJECT / "ritk" / "testing_data.json"
        if not dataset_path.exists():
            self.skipTest("Actual generated Rithika dataset is not inside this test package.")
        records = main.load_dataset(dataset_path)[1]
        self.assertEqual(len(records), 20)
        for record in records:
            incident = main.adapt_dataset_event(record)
            self.assertEqual(incident["incident_id"], record["incident_id"])
            self.assertEqual(incident["camera_event"]["camera_event_id"], record["camera_event_id"])
            self.assertEqual(incident["sensor_event"]["sensor_event_id"], record["sensor_event_id"])
            self.assertEqual(main.check_correlation(incident), [])


if __name__ == "__main__":
    unittest.main()
