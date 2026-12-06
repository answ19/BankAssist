"""Check the final-evaluation helpers on a tiny fake file (never the official test set)."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import coverage_analysis
import final_test_evaluation


class FinalTestEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def write_csv(self, rows):
        path = self.root / "test.csv"
        path.write_text("text,category\n" + "".join("{},{}\n".format(*row) for row in rows),
                        encoding="utf-8")
        return path

    def test_reads_rows_and_checks_labels(self):
        path = self.write_csv([("Where is my card?", "card_arrival"),
                               ("Card stolen", "lost_or_stolen_card")])
        with mock.patch.object(final_test_evaluation, "EXPECTED_TEST_COUNT", 2):
            rows = final_test_evaluation.read_test_set(
                path, ["card_arrival", "lost_or_stolen_card"])
            self.assertEqual(rows[1], (2, "Card stolen", "lost_or_stolen_card"))
            with self.assertRaises(ValueError):
                final_test_evaluation.read_test_set(path, ["card_arrival"])

    def test_wrong_row_count_is_rejected(self):
        path = self.write_csv([("Where is my card?", "card_arrival")])
        with self.assertRaises(ValueError):
            final_test_evaluation.read_test_set(path, ["card_arrival"])

    def test_predictions_file_is_readable_by_coverage_analysis(self):
        predictions = [{"query": "Where is my card?", "predicted_intent": "card_arrival",
                        "confidence_score": 0.93,
                        "top_intents": [("card_arrival", 0.93), ("card_delivery_estimate", 0.04)],
                        "model_name": "tfidf-logreg-baseline"}]
        path = self.root / "predictions.csv"
        final_test_evaluation.write_predictions(
            predictions, [(1, "Where is my card?", "card_arrival")], path)
        true, predicted, scores, queries = coverage_analysis.read_predictions(path)
        self.assertEqual((true, predicted, scores, queries),
                         (["card_arrival"], ["card_arrival"], [0.93], ["Where is my card?"]))


if __name__ == "__main__":
    unittest.main()
