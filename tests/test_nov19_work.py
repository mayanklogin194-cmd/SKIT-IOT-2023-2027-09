"""Tests for the 19 Nov 2026 work: correlation analysis, model comparison, /models/info.

Owner: Atharva Khandal. Run: python -m pytest tests/test_nov19_work.py
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "api"))

from score_engagement_correlation import build_correlations, pearson, strength_label  # noqa: E402
from model_comparison_summary import compare_models, load_metrics, per_class_recall  # noqa: E402


class CorrelationTests(unittest.TestCase):
    def test_perfect_positive_and_negative(self):
        self.assertEqual(pearson([1, 2, 3, 4], [2, 4, 6, 8]), 1.0)
        self.assertEqual(pearson([1, 2, 3, 4], [8, 6, 4, 2]), -1.0)

    def test_no_variation_or_too_few_points_returns_none(self):
        self.assertIsNone(pearson([1, 1, 1], [1, 2, 3]))
        self.assertIsNone(pearson([1, 2], [1, 2]))

    def test_length_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            pearson([1, 2, 3], [1, 2])

    def test_strength_labels(self):
        self.assertEqual(strength_label(0.85), "strong positive")
        self.assertEqual(strength_label(-0.5), "moderate negative")
        self.assertEqual(strength_label(0.05), "negligible")
        self.assertEqual(strength_label(None), "not available")

    def test_invalid_values_are_skipped(self):
        rows = [
            {"total_clicks": 10, "active_days": 1, "avg_score": 40, "risk": 0.9},
            {"total_clicks": 20, "active_days": 2, "avg_score": 50, "risk": 0.7},
            {"total_clicks": 30, "active_days": 3, "avg_score": 60, "risk": 0.5},
            {"total_clicks": "bad", "active_days": 4, "avg_score": 70, "risk": 0.3},
            {"total_clicks": float("nan"), "active_days": 5, "avg_score": 80, "risk": 0.1},
        ]
        report = build_correlations(rows)
        clicks_days = next(p for p in report["correlations"]
                           if p["x"] == "total_clicks" and p["y"] == "active_days")
        self.assertEqual(clicks_days["pairs_used"], 3)
        self.assertEqual(clicks_days["pearson_r"], 1.0)
        self.assertEqual(report["records_processed"], 5)

    def test_report_covers_all_six_field_pairs(self):
        self.assertEqual(len(build_correlations([])["correlations"]), 6)


class ModelComparisonTests(unittest.TestCase):
    PAYLOAD = {
        "selected": "XGBoost",
        "models": {
            "XGBoost": {"accuracy": 0.60, "f1_macro": 0.50, "f1_weighted": 0.55,
                        "labels": ["A", "B"], "confusion_matrix": [[6, 4], [1, 9]]},
            "LightGBM": {"accuracy": 0.55, "f1_macro": 0.52, "f1_weighted": 0.55,
                         "labels": ["A", "B"], "confusion_matrix": [[5, 5], [4, 6]]},
        },
    }

    def test_per_class_recall(self):
        self.assertEqual(per_class_recall(["A", "B"], [[6, 4], [1, 9]]), {"A": 0.6, "B": 0.9})

    def test_non_square_matrix_rejected(self):
        with self.assertRaises(ValueError):
            per_class_recall(["A", "B"], [[1, 2, 3], [4, 5, 6]])

    def test_metric_winners_and_ties(self):
        result = compare_models(self.PAYLOAD)
        self.assertEqual(result["scalar_metrics"]["accuracy"]["higher"], "XGBoost")
        self.assertEqual(result["scalar_metrics"]["f1_macro"]["higher"], "LightGBM")
        self.assertEqual(result["scalar_metrics"]["f1_weighted"]["higher"], "tie")
        self.assertEqual(result["metric_wins"], {"XGBoost": 1, "LightGBM": 1})

    def test_missing_model_rejected(self):
        payload = {"models": {"XGBoost": self.PAYLOAD["models"]["XGBoost"],
                              "Other": self.PAYLOAD["models"]["LightGBM"]}}
        with self.assertRaises(ValueError):
            compare_models(payload)

    def test_real_saved_metrics_load_and_compare(self):
        result = compare_models(load_metrics(ROOT / "reports" / "gbm_metrics.json"))
        self.assertEqual(len(result["per_class_recall"]), 4)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_metrics(ROOT / "reports" / "does_not_exist.json")


class ModelInfoRouteTests(unittest.TestCase):
    def make_client(self, report_dir):
        from flask import Flask
        from model_info import register_model_info
        app = Flask(__name__)
        register_model_info(app, report_dir)
        return app.test_client()

    def test_returns_saved_metrics(self):
        body = self.make_client(ROOT / "reports").get("/models/info").get_json()
        self.assertEqual(body["outcome_classifier"]["selected"], "XGBoost")
        self.assertIn("LightGBM", body["outcome_classifier"]["models"])
        self.assertEqual(body["grade_regressor"]["model"], "RandomForestRegressor")

    def test_missing_reports_return_404(self):
        response = self.make_client(ROOT / "reports" / "nowhere").get("/models/info")
        self.assertEqual(response.status_code, 404)

    def test_malformed_metrics_return_500(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "rf_metrics.json").write_text("{}")
            Path(folder, "gbm_metrics.json").write_text(json.dumps({"models": {}}))
            response = self.make_client(folder).get("/models/info")
        self.assertEqual(response.status_code, 500)

    def test_post_not_allowed(self):
        self.assertEqual(self.make_client(ROOT / "reports").post("/models/info").status_code, 405)


if __name__ == "__main__":
    unittest.main()
