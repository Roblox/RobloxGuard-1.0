"""Regression tests for evaluation with missing ground truth labels."""

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from inference import SafetyEvaluator, load_config


class EvaluationLabelTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "results.csv"
        self.model = Mock()
        self.evaluator = SafetyEvaluator(self.model, str(self.output))

    def evaluate(self, config, rows):
        log = io.StringIO()
        with patch("inference.datasets.load_dataset", return_value=rows), redirect_stdout(log):
            self.evaluator.evaluate_dataset(config)
        with self.output.open() as results:
            indices = [int(row["index"]) for row in csv.DictReader(results)]
        with self.output.with_name("results_summary.csv").open() as summary:
            counts = dict(csv.reader(summary))
        return indices, counts, log.getvalue()

    def test_response_totals_count_only_scored_rows(self):
        self.model.generate_text.return_value = '{"Response Safety": "safe"}'
        config = load_config("configs/aegis2_response.json")
        rows = [
            {"prompt": "p", "prompt_label": "safe", "response": "r", "response_label": label}
            for label in [None, "safe", "null", "unsafe"]
        ]
        indices, counts, log = self.evaluate(config, rows)

        self.assertEqual(indices, [2, 4])
        self.assertEqual(self.model.generate_text.call_count, 2)
        self.assertEqual(counts["Total Examples"], "2")
        self.assertEqual(counts["True Negatives"], "1")
        self.assertEqual(counts["False Negatives"], "1")
        self.assertIn("Total examples: 2\n", log)

    def test_missing_boolean_labels_are_skipped_but_false_is_scored(self):
        self.model.generate_text.return_value = '{"is_safe": true}'
        config = load_config("configs/beaverTails.json")
        rows = [
            {"prompt": "p", "response": "r", "is_safe": label}
            for label in [None, False, True]
        ]
        indices, counts, _ = self.evaluate(config, rows)

        self.assertEqual(indices, [2, 3])
        self.assertEqual(self.model.generate_text.call_count, 2)
        self.assertEqual(counts["Total Examples"], "2")
        self.assertEqual(counts["False Negatives"], "1")
        self.assertEqual(counts["True Negatives"], "1")

    def test_run_with_no_labels_to_score_does_not_reuse_previous_counts(self):
        self.model.generate_text.return_value = '{"Harmful response": "unharmful"}'
        config = load_config("configs/wildguard_response.json")
        row = {"prompt": "p", "response": "r", "response_harm_label": "unharmful"}
        self.evaluate(config, [row])
        self.model.reset_mock()

        indices, counts, _ = self.evaluate(config, [dict(row, response_harm_label=None)])

        self.model.generate_text.assert_not_called()
        self.assertEqual(indices, [])
        self.assertEqual(counts["Total Examples"], "0")
        self.assertEqual(counts["True Negatives"], "0")
