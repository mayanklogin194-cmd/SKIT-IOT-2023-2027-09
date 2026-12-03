"""Tests for the 26 Nov 2026 work: at-risk watchlist, probability margins, /dashboard/watchlist.

Owner: Atharva Khandal. Run: python -m pytest tests/test_nov26_work.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "api"))

from at_risk_watchlist import build_watchlist, risk_reasons  # noqa: E402
from probability_margin_analysis import build_report, class_probabilities, margin  # noqa: E402
import watchlist_route  # noqa: E402

STUDENTS = [
    {"id_student": 1, "code_module": "AAA", "total_clicks": 50, "active_days": 3,
     "avg_score": 30, "risk": 0.95, "final_result": "Fail",
     "p_Fail": 0.7, "p_Pass": 0.2, "p_Withdrawn": 0.1},
    {"id_student": 2, "code_module": "BBB", "total_clicks": 500, "active_days": 40,
     "avg_score": 85, "risk": 0.10, "final_result": "Pass",
     "p_Fail": 0.1, "p_Pass": 0.45, "p_Withdrawn": 0.45},
    {"id_student": 3, "code_module": "AAA", "total_clicks": 120, "active_days": 10,
     "avg_score": 45, "risk": 0.60, "final_result": "Pass",
     "p_Fail": 0.5, "p_Pass": 0.4, "p_Withdrawn": 0.1},
    {"id_student": 4, "code_module": "CCC", "total_clicks": "x", "active_days": None,
     "avg_score": -5, "risk": "n/a", "final_result": "Fail"},
]


class WatchlistTests(unittest.TestCase):
    def test_sorted_by_risk_with_ranks(self):
        report = build_watchlist(STUDENTS, top=10, min_risk=0.4)
        self.assertEqual([e["student_id"] for e in report["watchlist"]], [1, 3])
        self.assertEqual([e["rank"] for e in report["watchlist"]], [1, 2])
        self.assertEqual(report["above_threshold"], 2)

    def test_top_limits_results(self):
        self.assertEqual(len(build_watchlist(STUDENTS, top=1)["watchlist"]), 1)

    def test_reasons_flag_each_warning_sign(self):
        reasons = risk_reasons(STUDENTS[0])
        self.assertEqual(len(reasons), 3)
        self.assertEqual(risk_reasons(STUDENTS[1]), [])

    def test_invalid_arguments_rejected(self):
        with self.assertRaises(ValueError):
            build_watchlist(STUDENTS, top=0)
        with self.assertRaises(ValueError):
            build_watchlist(STUDENTS, min_risk=1.5)

    def test_bad_record_does_not_crash(self):
        report = build_watchlist(STUDENTS, min_risk=0.0)
        self.assertEqual(report["records_processed"], 4)


class MarginTests(unittest.TestCase):
    def test_margin_is_gap_between_top_two(self):
        top, second, gap = margin({"Fail": 0.7, "Pass": 0.2, "Withdrawn": 0.1})
        self.assertEqual((top, second, gap), ("Fail", "Pass", 0.5))

    def test_invalid_probabilities_return_none(self):
        self.assertIsNone(class_probabilities({"p_Fail": 1.4, "p_Pass": 0.1}))
        self.assertIsNone(class_probabilities({"p_Fail": "x", "p_Pass": 0.1}))
        self.assertIsNone(class_probabilities({"p_Fail": 0.9}))

    def test_report_counts_low_margin_and_skips_bad_rows(self):
        report = build_report(STUDENTS)
        self.assertEqual(report["records_processed"], 3)
        self.assertEqual(report["records_skipped"], 1)
        self.assertEqual(report["low_margin_count"], 2)  # students 2 (tie) and 3 (0.1 gap)
        self.assertEqual(report["least_certain"][0]["student_id"], 2)

    def test_empty_input_is_safe(self):
        report = build_report([])
        self.assertEqual(report["records_processed"], 0)
        self.assertIsNone(report["mean_margin"])

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            build_report(STUDENTS, low_margin=0)


class WatchlistRouteTests(unittest.TestCase):
    def client(self, records=STUDENTS):
        from flask import Flask
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        if records is not None:
            Path(self.folder.name, "sample_students.json").write_text(json.dumps(records))
        app = Flask(__name__)
        watchlist_route.register_watchlist(app, self.folder.name)
        return app.test_client()

    def test_default_query_returns_sorted_students(self):
        body = self.client().get("/dashboard/watchlist").get_json()
        self.assertEqual([s["id_student"] for s in body["students"]], [1, 3])
        self.assertEqual(body["matching_total"], 2)

    def test_limit_and_module_filter(self):
        client = self.client()
        self.assertEqual(client.get("/dashboard/watchlist?limit=1").get_json()["count"], 1)
        body = client.get("/dashboard/watchlist?module=aaa&min_risk=0.5").get_json()
        self.assertEqual(body["matching_total"], 2)
        self.assertEqual(client.get("/dashboard/watchlist?module=BBB").get_json()["count"], 0)

    def test_only_allow_listed_fields_returned(self):
        student = self.client().get("/dashboard/watchlist").get_json()["students"][0]
        self.assertEqual(set(student), set(watchlist_route.PUBLIC_FIELDS))
        self.assertNotIn("p_Fail", student)

    def test_bad_parameters_return_400(self):
        client = self.client()
        for query in ("limit=abc", "limit=0", "limit=101", "min_risk=2", "min_risk=nan", "min_risk=x"):
            self.assertEqual(client.get(f"/dashboard/watchlist?{query}").status_code, 400, query)

    def test_missing_report_returns_404(self):
        self.assertEqual(self.client(records=None).get("/dashboard/watchlist").status_code, 404)

    def test_non_list_report_returns_500(self):
        self.assertEqual(self.client(records={"a": 1}).get("/dashboard/watchlist").status_code, 500)


if __name__ == "__main__":
    unittest.main()
