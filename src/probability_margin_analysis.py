"""Analyse the margin between the top two predicted outcome probabilities.

Owner: Kripendra Singh (weekly work, 26 Nov 2026)
Run from project root: python src/probability_margin_analysis.py
Input:  reports/sample_students.json   (columns p_Distinction, p_Fail, p_Pass, p_Withdrawn)
Output: reports/probability_margin_analysis.json

A small margin means the model was torn between two outcomes. This complements
prediction_confidence_analysis.py (confidence/entropy). The margin is not a
calibrated probability of being correct, and the data are saved sample records only.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "reports" / "sample_students.json"
OUTPUT_FILE = ROOT / "reports" / "probability_margin_analysis.json"
PROB_PREFIX = "p_"
LOW_MARGIN = 0.15


def load_records(path=INPUT_FILE):
    if not Path(path).exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("Student report must contain a JSON list")
    return [row for row in rows if isinstance(row, dict)]


def class_probabilities(record):
    """Return {class: probability} or None if the record has no valid probabilities."""
    probs = {}
    for key, value in record.items():
        if not key.startswith(PROB_PREFIX):
            continue
        if isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number) or not 0 <= number <= 1:
            return None
        probs[key[len(PROB_PREFIX):]] = number
    return probs if len(probs) >= 2 else None


def margin(probs):
    """Return (top_class, second_class, margin) for a probability dict."""
    ordered = sorted(probs.items(), key=lambda item: (-item[1], item[0]))
    return ordered[0][0], ordered[1][0], round(ordered[0][1] - ordered[1][1], 4)


def build_report(records, low_margin=LOW_MARGIN):
    if not 0 < low_margin < 1:
        raise ValueError("low_margin must be between 0 and 1")
    rows, skipped = [], 0
    for record in records:
        probs = class_probabilities(record)
        if probs is None:
            skipped += 1
            continue
        top, second, gap = margin(probs)
        rows.append({
            "student_id": record.get("id_student"),
            "predicted": top,
            "runner_up": second,
            "margin": gap,
            "low_margin": gap < low_margin,
            "actual": record.get("final_result"),
        })

    def accuracy(group):
        known = [r for r in group if r["actual"] is not None]
        if not known:
            return None
        return round(sum(r["predicted"] == r["actual"] for r in known) / len(known), 4)

    low = [r for r in rows if r["low_margin"]]
    high = [r for r in rows if not r["low_margin"]]
    return {
        "records_processed": len(rows),
        "records_skipped": skipped,
        "low_margin_threshold": low_margin,
        "low_margin_count": len(low),
        "mean_margin": round(sum(r["margin"] for r in rows) / len(rows), 4) if rows else None,
        "accuracy_low_margin": accuracy(low),
        "accuracy_clear_margin": accuracy(high),
        "least_certain": sorted(rows, key=lambda r: r["margin"])[:5],
        "note": "Sample-level descriptive analysis; margin is not a calibrated "
                "probability of correctness.",
    }


def main():
    report = build_report(load_records())
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote margin analysis for {report['records_processed']} records to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
