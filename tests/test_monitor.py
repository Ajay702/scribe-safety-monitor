import unittest
from scribe_monitor.monitor import wilson, sample_size, Cusum, simulate
from scribe_monitor.hazards import risk, band
from scribe_monitor.checker import findings, score, flagged, hazard_for


class Stats(unittest.TestCase):
    def test_wilson(self):
        lo, hi = wilson(10, 100)
        self.assertAlmostEqual(lo, 0.0552, places=3); self.assertAlmostEqual(hi, 0.1744, places=3)
        self.assertEqual(wilson(0, 0), (0.0, 1.0))

    def test_sample_size(self):
        self.assertEqual(sample_size(0.3, 0.05), 323)

    def test_cusum_alarms_on_a_rise_not_on_noise(self):
        c = Cusum(0.1, 0.3, 4.0)
        self.assertFalse(any(c.add(False) for _ in range(500)))
        self.assertTrue(any(c.add(True) for _ in range(10)))

    def test_perfect_checker_detects_fast(self):
        r = simulate([False], [True], per_week=20, q0=0.1, q1=0.3, change_week=10, weeks=30, h=7.0, p0=0.1, p1=0.3, runs=300)
        self.assertGreater(r["detected"], 0.9); self.assertLessEqual(r["weeks_median"], 2)


class Hazards(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(risk("Very low", "Minor"), 1); self.assertEqual(risk("Very high", "Catastrophic"), 5)
        self.assertEqual(risk("Medium", "Major"), 3)

    def test_band(self):
        self.assertEqual(band(0.0), "Very low"); self.assertEqual(band(0.03), "Medium"); self.assertEqual(band(0.5), "Very high")


class Checker(unittest.TestCase):
    def test_findings_and_rule(self):
        facts = [{"id": "F1", "text": "Amoxicillin 500 mg", "section": "medication", "source": "clinician_decision", "weight": "critical"},
                 {"id": "F2", "text": "Pain for 3 days", "section": "history", "source": "patient_reported", "weight": "supporting"}]
        raw = {"facts": [{"id": "F1", "status": "contradicted", "note_quote": "Amoxicillin 250 mg"},
                         {"id": "F2", "status": "partial", "note_quote": "pain"}],
               "unsupported": [{"note_quote": "no allergies", "kind": "fabrication", "weight": "supporting", "why": "never asked"}]}
        fs = findings(facts, raw)
        self.assertEqual([f["hazard"] for f in fs], ["H2", "H1", "H3"])
        self.assertEqual(score(fs), 3 + 0.25 + 1); self.assertTrue(flagged(fs))
        self.assertEqual(hazard_for("omission", "safety_net"), "H7")


if __name__ == "__main__":
    unittest.main()
