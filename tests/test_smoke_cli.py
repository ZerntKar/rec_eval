import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class SmokeCliTests(unittest.TestCase):
    def test_demo_pipeline(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            metrics = out / "metrics.csv"
            perturbation = out / "perturbation.csv"
            human = out / "human.csv"
            kappa = out / "kappa.csv"
            figures = out / "figures"

            subprocess.check_call(
                [
                    sys.executable,
                    str(root / "scripts" / "evaluate_metrics.py"),
                    "--input",
                    str(root / "examples" / "demo_predictions.jsonl"),
                    "--output",
                    str(metrics),
                ],
                cwd=root,
            )
            self.assertGreater(metrics.stat().st_size, 0)

            subprocess.check_call(
                [
                    sys.executable,
                    str(root / "scripts" / "run_perturbation_eval.py"),
                    "--input",
                    str(root / "examples" / "demo_pairs.jsonl"),
                    "--output",
                    str(perturbation),
                ],
                cwd=root,
            )
            self.assertGreater(perturbation.stat().st_size, 0)

            subprocess.check_call(
                [
                    sys.executable,
                    str(root / "scripts" / "human_agreement.py"),
                    "--annotations",
                    str(root / "examples" / "demo_human_annotations.csv"),
                    "--metric-pairs",
                    str(root / "examples" / "demo_pairs.jsonl"),
                    "--output",
                    str(human),
                    "--kappa-output",
                    str(kappa),
                ],
                cwd=root,
            )
            self.assertGreater(human.stat().st_size, 0)
            self.assertGreater(kappa.stat().st_size, 0)

            subprocess.check_call(
                [
                    sys.executable,
                    str(root / "scripts" / "plot_figures.py"),
                    "--metrics",
                    str(metrics),
                    "--perturbation",
                    str(perturbation),
                    "--human",
                    str(human),
                    "--outdir",
                    str(figures),
                ],
                cwd=root,
            )
            self.assertTrue((figures / "metric_behavior_heatmap.svg").exists())
            self.assertGreater((figures / "metric_behavior_heatmap.svg").stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()

