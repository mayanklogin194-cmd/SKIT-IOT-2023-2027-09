"""Measure how engagement relates to scores and risk in the saved sample predictions.

Owner: Mayank Rathore (weekly work, 19 Nov 2026)
Run from project root: python src/score_engagement_correlation.py
Input:  reports/sample_students.json
Output: reports/score_engagement_correlation.json

Pearson correlation is computed between total_clicks, active_days, avg_score and
risk. This is descriptive and covers only the saved sample records; correlation
does not prove that engagement causes better or worse results.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "reports" / "sample_students.json"
OUTPUT_FILE = ROOT / "reports" / "score_engagement_correlation.json"
FIELDS = ["total_clicks", "active_days", "avg_score", "risk"]


def load_records(path=INPUT_FILE):
    if not Path(path).exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("Student report must contain a JSON list")
    return [row for row in rows if isinstance(row, dict)]


def _number(value):
    """Return a finite float, or None when the value is missing or invalid."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def pearson(xs, ys):
    """Pearson correlation; None if fewer than 3 pairs or no variation."""
    if len(xs) != len(ys):
        raise ValueError("Both series must have the same length")
    n = len(xs)
    if n < 3:
        return None
    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0 or var_y == 0:
        return None
    return round(cov / math.sqrt(var_x * var_y), 4)


def strength_label(r):
    """Plain-language label for the size of a correlation."""
    if r is None:
        return "not available"
    size = abs(r)
    if size >= 0.7:
        label = "strong"
    elif size >= 0.4:
        label = "moderate"
    elif size >= 0.2:
        label = "weak"
    else:
        label = "negligible"
    if label == "negligible":
        return label
    return f"{label} {'positive' if r > 0 else 'negative'}"


def build_correlations(records):
    pairs = []
    for index, left in enumerate(FIELDS):
        for right in FIELDS[index + 1:]:
            xs, ys = [], []
            for row in records:
                x, y = _number(row.get(left)), _number(row.get(right))
                if x is not None and y is not None:
                    xs.append(x)
                    ys.append(y)
            r = pearson(xs, ys)
            pairs.append({"x": left, "y": right, "pairs_used": len(xs),
                          "pearson_r": r, "strength": strength_label(r)})
    strongest = max((p for p in pairs if p["pearson_r"] is not None),
                    key=lambda p: abs(p["pearson_r"]), default=None)
    return {
        "records_processed": len(records),
        "correlations": pairs,
        "strongest_pair": strongest,
        "note": "Descriptive statistics on saved sample predictions only; "
                "correlation is not causation.",
    }


def main():
    report = build_correlations(load_records())
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {len(report['correlations'])} correlations to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
