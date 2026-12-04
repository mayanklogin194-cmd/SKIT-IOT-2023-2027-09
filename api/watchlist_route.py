"""Register GET /dashboard/watchlist: highest-risk saved students, sorted and limited.

Owner: Priyanshu Joshi (weekly work, 26 Nov 2026)
Query parameters (all optional):
  limit     1-100, default 10
  min_risk  0-1,   default 0.4 (same alert threshold as /dashboard/alerts)
  module    course code such as CCC (case-insensitive)
Reads reports/sample_students.json only. Invalid parameters return HTTP 400.
"""
import json
import logging
import math
from pathlib import Path

from flask import jsonify, request

logger = logging.getLogger(__name__)
MAX_LIMIT = 100
PUBLIC_FIELDS = ["id_student", "code_module", "total_clicks", "active_days",
                 "avg_score", "risk", "final_result"]


def _risk(record):
    try:
        value = float(record.get("risk"))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def parse_query(args):
    """Validate query parameters and return (limit, min_risk, module)."""
    try:
        limit = int(args.get("limit", 10))
    except ValueError:
        raise ValueError("'limit' must be an integer.")
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"'limit' must be between 1 and {MAX_LIMIT}.")
    try:
        min_risk = float(args.get("min_risk", 0.4))
    except ValueError:
        raise ValueError("'min_risk' must be a number.")
    if not math.isfinite(min_risk) or not 0 <= min_risk <= 1:
        raise ValueError("'min_risk' must be between 0 and 1.")
    module = (args.get("module") or "").strip().upper() or None
    return limit, min_risk, module


def build_watchlist(records, limit=10, min_risk=0.4, module=None):
    selected = []
    for record in records:
        risk = _risk(record)
        if risk is None or risk < min_risk:
            continue
        if module and str(record.get("code_module", "")).upper() != module:
            continue
        selected.append(record)
    selected.sort(key=lambda r: (-_risk(r), str(r.get("id_student"))))
    return {
        "count": min(len(selected), limit),
        "matching_total": len(selected),
        "students": [{key: r.get(key) for key in PUBLIC_FIELDS} for r in selected[:limit]],
    }


def register_watchlist(app, report_dir):
    """Attach GET /dashboard/watchlist to the existing Flask app."""
    @app.get("/dashboard/watchlist")
    def watchlist():
        try:
            limit, min_risk, module = parse_query(request.args)
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        source = Path(report_dir) / "sample_students.json"
        try:
            records = json.loads(source.read_text(encoding="utf-8"))
            if not isinstance(records, list):
                raise ValueError("Student report must be a list")
        except FileNotFoundError:
            return jsonify({"error": "Student prediction report is not available"}), 404
        except (ValueError, json.JSONDecodeError):
            logger.warning("Watchlist data is invalid", exc_info=True)
            return jsonify({"error": "Student prediction data is invalid"}), 500
        records = [row for row in records if isinstance(row, dict)]
        return jsonify(build_watchlist(records, limit, min_risk, module)), 200
    return app
