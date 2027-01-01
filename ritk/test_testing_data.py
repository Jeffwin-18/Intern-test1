import copy
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_data as g  


class FlatSchemaTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(g.TESTING_CONFIG_PATH.read_text(encoding="utf-8"))
        self.data = g.generate_testing_data(self.config)

    def test_valid_counts_and_ids(self):
        self.assertEqual(g.validate_testing_data(self.data, self.config), [])
        self.assertEqual([r["event_id"] for r in self.data], list(range(1, 21)))
        self.assertEqual([r["storage_unit_id"] for r in self.data],
                         [f"STO-A{n}" for n in range(101, 121)])
        self.assertEqual(Counter(r["status"] for r in self.data),
                         {"Normal": 7, "Abnormal": 7, "Suspicious": 6})
        for field in ("incident_id", "camera_event_id", "sensor_event_id"):
            self.assertEqual(len({r[field] for r in self.data}), 20)

    def test_no_nested_containers(self):
        for record in self.data:
            self.assertNotIn("camera_data", record)
            self.assertNotIn("sensor_data", record)
            self.assertNotIn("storage_id", record)

    def test_broken_records_are_rejected(self):
        changes = {
            "incident_id": "INC-0002", "camera_event_id": "CEV-0002",
            "sensor_event_id": "bad", "storage_unit_id": "STO-A151",
            "camera_id": "CAM-A102", "sensor_id": "SEN-A102",
            "sensor_detected_activity": "Other", "timestamp": "bad",
            "event_id": "1", "camera_data": {},
        }
        for field, value in changes.items():
            with self.subTest(field=field):
                bad = copy.deepcopy(self.data)
                bad[0][field] = value
                self.assertTrue(g.validate_testing_data(bad, self.config))

    def test_saved_file_matches_generator(self):
        saved = json.loads(g.TESTING_OUTPUT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(saved, self.data)

    def test_legacy_generation_is_unchanged(self):
        self.assertEqual(g.validate(g.generate_events()), [])


if __name__ == "__main__":
    unittest.main()