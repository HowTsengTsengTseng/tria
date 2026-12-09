"""Focused checks for AVP labels and one-to-one onset scoring."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
import sys


MODULE = Path(__file__).resolve().parents[1] / "scripts/eval_nmf.py"
spec = importlib.util.spec_from_file_location("eval_nmf", MODULE)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
sys.path.insert(0, str(MODULE.parent))
from kad_avbench import kad_score


class EvaluationTests(unittest.TestCase):
    def test_avp_window_offsets_and_hihat_merge(self):
        with tempfile.TemporaryDirectory() as directory:
            annotations = Path(directory) / "example.csv"
            annotations.write_text("0.9,kd\n1.01,kd\n1.05,sd\n1.08,hhc\n1.12,hho\n5.2,kd\n")
            events = ev.onset_labels(annotations, offset=1, duration=4)
            for label, expected in {"kick": [.01], "snare": [.05], "hihat": [.08, .12]}.items():
                self.assertEqual(len(events[label]), len(expected))
                for observed, target in zip(events[label], expected):
                    self.assertAlmostEqual(observed, target)

    def test_duplicate_predictions_only_match_once(self):
        self.assertEqual(ev.counts([.5], [.49, .51], .03), (1, 1, 0))
        self.assertEqual(ev.counts([.5], [.54], .03), (0, 1, 1))
        self.assertEqual(ev.counts([], [], .03), (0, 0, 0))

    def test_kad_is_symmetric_only_with_fixed_reference_bandwidth(self):
        import torch

        x = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
        same = kad_score(x, x)
        shifted = kad_score(x, x + 3)
        self.assertLess(same, shifted)
        self.assertAlmostEqual(kad_score(x, x + 3), kad_score(x.flip(0), (x + 3).flip(0)))
        with self.assertRaises(ValueError):
            kad_score(x[:1], x)


if __name__ == "__main__":
    unittest.main()
