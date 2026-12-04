"""Compare the saved XGBoost and LightGBM final-outcome classifiers side by side.

Owner: Kripendra Singh (weekly work, 19 Nov 2026)
Run from project root: python src/model_comparison_summary.py
Input:  reports/gbm_metrics.json
Output: reports/model_comparison_summary.json

Uses only the held-out metrics already saved by the training pipeline; no model is
retrained here. Differences are reported as measured, without claiming that a gap
this small is statistically significant.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "reports" / "gbm_metrics.json"
OUTPUT_FILE = ROOT / "reports" / "model_comparison_summary.json"
SCALAR_METRICS = ["accuracy", "f1_macro", "f1_weighted"]


def load_metrics(path=INPUT_FILE):
    if not Path(path).exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload.get("models"), dict) or len(payload["models"]) < 2:
        raise ValueError("Metrics file must contain at least two models")
    return payload


def per_class_recall(labels, matrix):
    """Recall per class from a confusion matrix (rows = actual class)."""
    if len(matrix) != len(labels) or any(len(row) != len(labels) for row in matrix):
        raise ValueError("Confusion matrix must be square and match the labels")
    recalls = {}
    for index, label in enumerate(labels):
        actual = sum(matrix[index])
        recalls[label] = round(matrix[index][index] / actual, 4) if actual else 0.0
    return recalls


def compare_models(payload, first="XGBoost", second="LightGBM"):
    models = payload["models"]
    if first not in models or second not in models:
        raise ValueError(f"Both {first} and {second} are required")
    a, b = models[first], models[second]

    metrics = {}
    for name in SCALAR_METRICS:
        va, vb = float(a[name]), float(b[name])
        metrics[name] = {
            first: round(va, 4), second: round(vb, 4),
            "difference": round(va - vb, 4),
            "higher": first if va > vb else second if vb > va else "tie",
        }

    recall_a = per_class_recall(a["labels"], a["confusion_matrix"])
    recall_b = per_class_recall(b["labels"], b["confusion_matrix"])
    classes = []
    for label in a["labels"]:
        classes.append({
            "class": label, f"{first}_recall": recall_a[label],
            f"{second}_recall": recall_b.get(label),
            "difference": round(recall_a[label] - recall_b.get(label, 0.0), 4),
        })

    wins = {first: 0, second: 0}
    for metric in metrics.values():
        if metric["higher"] in wins:
            wins[metric["higher"]] += 1
    return {
        "selected_model": payload.get("selected"),
        "scalar_metrics": metrics,
        "per_class_recall": classes,
        "metric_wins": wins,
        "note": "Computed from saved held-out metrics. Small gaps may be within "
                "run-to-run noise; no significance test is claimed.",
    }


def main():
    report = compare_models(load_metrics())
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote model comparison to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
