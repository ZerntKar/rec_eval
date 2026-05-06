import unittest

from trustrec_eval.metrics import compute_fehr, compute_nfcr, compute_pehr


class MetricTests(unittest.TestCase):
    def test_fehr_all_supported(self):
        records = [
            {
                "explanation_features": {"positive": ["battery"], "negative": []},
                "item_features": ["battery"],
            }
        ]
        self.assertEqual(compute_fehr(records), 0.0)

    def test_fehr_partial_unsupported(self):
        records = [
            {
                "explanation_features": {"positive": ["battery", "oled"], "negative": []},
                "item_features": ["battery"],
            }
        ]
        self.assertAlmostEqual(compute_fehr(records), 0.5)

    def test_fehr_empty_explanation(self):
        records = [{"explanation_features": {"positive": [], "negative": []}, "item_features": ["battery"]}]
        self.assertEqual(compute_fehr(records), 0.0)

    def test_pehr_exact_match(self):
        records = [
            {
                "explanation_features": {"positive": ["battery"]},
                "user_positive_features": ["battery"],
            }
        ]
        self.assertEqual(compute_pehr(records), 0.0)

    def test_pehr_mismatch(self):
        records = [
            {
                "explanation_features": {"positive": ["poster design"]},
                "user_positive_features": ["battery"],
            }
        ]
        self.assertEqual(compute_pehr(records), 1.0)

    def test_pehr_semantic_score(self):
        records = [
            {
                "explanation_features": {"positive": ["long battery"]},
                "user_positive_features": ["travel"],
                "preference_scores": {"long battery": 0.8},
            }
        ]
        self.assertEqual(compute_pehr(records, tau=0.5), 0.0)

    def test_nfcr_partial_overlap(self):
        records = [
            {
                "explanation_features": {"negative": ["low screen", "heavy"]},
                "ground_truth_negative_features": ["low screen", "expensive"],
            }
        ]
        scores = compute_nfcr(records)
        self.assertAlmostEqual(scores["N-FCR-P"], 0.5)
        self.assertAlmostEqual(scores["N-FCR-R"], 0.5)
        self.assertAlmostEqual(scores["N-FCR-F1"], 0.5)

    def test_nfcr_empty_prediction_and_gold(self):
        scores = compute_nfcr([{"explanation_features": {"negative": []}, "ground_truth_negative_features": []}])
        self.assertEqual(scores["N-FCR-P"], 0.0)
        self.assertEqual(scores["N-FCR-R"], 0.0)
        self.assertEqual(scores["N-FCR-F1"], 0.0)


if __name__ == "__main__":
    unittest.main()

