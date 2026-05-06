import unittest

from trustrec_eval.directions import metric_prefers_original
from trustrec_eval.perturbation import summarize_perturbations


class PerturbationTests(unittest.TestCase):
    def test_metric_directions(self):
        self.assertTrue(metric_prefers_original("BLEU-4", 10.0, 5.0))
        self.assertTrue(metric_prefers_original("F-EHR", 0.1, 0.4))
        self.assertFalse(metric_prefers_original("P-EHR", 0.5, 0.2))

    def test_summary(self):
        rows = [
            {
                "Metric": "F-EHR",
                "Family": "Factuality",
                "OriginalScore": 0.1,
                "PerturbedScore": 0.4,
                "Direction": "lower",
            },
            {
                "Metric": "F-EHR",
                "Family": "Control",
                "OriginalScore": 0.1,
                "PerturbedScore": 0.11,
                "Direction": "lower",
            },
        ]
        summary = summarize_perturbations(rows, stability_threshold=0.05)
        by_family = {row["Family"]: row for row in summary}
        self.assertGreater(by_family["Factuality"]["Sensitivity"], 0.0)
        self.assertEqual(by_family["Control"]["Correct"], 1.0)


if __name__ == "__main__":
    unittest.main()

