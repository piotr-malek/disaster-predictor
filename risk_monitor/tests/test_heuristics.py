import unittest

from risk_monitor.heuristics import as_sentence, change_label, lead_hazard, nearest_region, rank_regions


class TestHeuristics(unittest.TestCase):
    def test_lead_hazard(self):
        self.assertEqual(lead_hazard({"flood": 0, "fire": 2, "drought": 3}), "drought")
        self.assertEqual(lead_hazard({"flood": 2, "fire": 2}), "flood")
        self.assertIsNone(lead_hazard({"flood": 1, "fire": 0}))

    def test_rank_regions(self):
        scores = {
            "calm": {"flood": 1, "fire": 1},
            "one_high": {"fire": 3},
            "two_high": {"flood": 3, "fire": 3},
            "dry": {"fire": 2, "drought": 3},
        }
        self.assertEqual(rank_regions(scores), ["two_high", "dry", "one_high"])
        self.assertEqual(rank_regions(scores, "fire"), ["two_high", "one_high", "dry"])
        self.assertEqual(rank_regions(scores, "landslide"), [])

    def test_change_label(self):
        self.assertEqual(change_label(3, 1), "up from low")
        self.assertEqual(change_label(0, 2), "down from medium")
        self.assertEqual(change_label(2, 2), "")
        self.assertEqual(change_label(2, None), "")

    def test_as_sentence(self):
        self.assertEqual(as_sentence("rain fell"), "Rain fell.")
        self.assertEqual(as_sentence("Rain fell."), "Rain fell.")
        self.assertEqual(as_sentence(None), "")

    def test_nearest_region(self):
        regions = [
            {"region": "A", "lat": 0.0, "lon": 0.0},
            {"region": "B", "lat": 10.0, "lon": 10.0},
        ]
        self.assertEqual(nearest_region(0.1, 0.1, regions), "A")
        self.assertIsNone(nearest_region(0.1, 0.1, []))


if __name__ == "__main__":
    unittest.main()
