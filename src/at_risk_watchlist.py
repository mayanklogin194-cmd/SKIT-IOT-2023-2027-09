"""Build a ranked watchlist of the highest-risk students with plain-language reasons.

Owner: Mayank Rathore (weekly work, 26 Nov 2026)
Run from project root: python src/at_risk_watchlist.py [--top 10] [--min-risk 0.4]
Input:  reports/sample_students.json
Output: reports/at_risk_watchlist.json

The watchlist is a prioritised list for human follow-up, not an automated decision
about any student. It only covers the saved sample predictions.
"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "reports" / "sample_students.json"
OUTPUT_FILE = ROOT / "reports" / "at_risk_watchlist.json"
LOW_CLICKS, LOW_ACTIVE_DAYS, LOW_SCORE = 100, 8, 50


def load_records(path=INPUT_FILE):
    if not Path(path).exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("Student report must contain a JSON list")
    return [row for row in rows if isinstance(row, dict)]


def _number(value, default=0.0):
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) and number >= 0 else default


def risk_reasons(record):
    """List the warning signs present in one student record."""
    reasons = []
    if _number(record.get("total_clicks")) < LOW_CLICKS:
        reasons.append(f"Low VLE activity (under {LOW_CLICKS} clicks)")
    if _number(record.get("active_days")) < LOW_ACTIVE_DAYS:
        reasons.append(f"Few active days (under {LOW_ACTIVE_DAYS})")
    if _number(record.get("avg_score")) < LOW_SCORE:
        reasons.append(f"Low average assessment score (under {LOW_SCORE})")
    return reasons


def build_watchlist(records, top=10, min_risk=0.4):
    if top < 1:
        raise ValueError("top must be at least 1")
    if not 0 <= min_risk <= 1:
        raise ValueError("min_risk must be between 0 and 1")
    flagged = [r for r in records if _number(r.get("risk")) >= min_risk]
    flagged.sort(key=lambda r: (-_number(r.get("risk")), str(r.get("id_student"))))
    entries = []
    for rank, record in enumerate(flagged[:top], start=1):
        entries.append({
            "rank": rank,
            "student_id": record.get("id_student"),
            "module": record.get("code_module", "Unknown"),
            "risk": round(_number(record.get("risk")), 4),
            "reasons": risk_reasons(record) or ["No single warning sign; risk comes from the model"],
        })
    return {
        "records_processed": len(records),
        "above_threshold": len(flagged),
        "min_risk": min_risk,
        "top": top,
        "watchlist": entries,
        "note": "Prioritised list for human follow-up; not an automated decision.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--min-risk", type=float, default=0.4)
    args = parser.parse_args()
    report = build_watchlist(load_records(), top=args.top, min_risk=args.min_risk)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {len(report['watchlist'])} watchlist entries to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
