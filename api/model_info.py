"""Register GET /models/info: read-only summary of the saved model metrics.

Owner: Priyanshu Joshi (weekly work, 19 Nov 2026)
Reads reports/rf_metrics.json and reports/gbm_metrics.json. Returns metrics and
hyper-parameters only; no student data and no model files are exposed.
"""
import json
import logging
from pathlib import Path

from flask import jsonify

logger = logging.getLogger(__name__)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_model_info(report_dir):
    """Assemble the model summary; raises FileNotFoundError if a report is missing."""
    report_dir = Path(report_dir)
    rf = _read_json(report_dir / "rf_metrics.json")
    gbm = _read_json(report_dir / "gbm_metrics.json")
    classifiers = {
        name: {
            "accuracy": round(values["accuracy"], 4),
            "f1_macro": round(values["f1_macro"], 4),
            "params": values.get("params", {}),
        }
        for name, values in gbm.get("models", {}).items()
    }
    return {
        "grade_regressor": {
            "model": "RandomForestRegressor",
            "rmse": round(rf["rmse"], 4),
            "mae": round(rf["mae"], 4),
            "r2": round(rf["r2"], 4),
            "params": rf.get("params", {}),
        },
        "outcome_classifier": {
            "selected": gbm.get("selected"),
            "classes": gbm.get("classes", []),
            "n_train": gbm.get("n_train"),
            "n_test": gbm.get("n_test"),
            "models": classifiers,
        },
        "note": "Held-out metrics saved by the training pipeline.",
    }


def register_model_info(app, report_dir):
    """Attach GET /models/info to the existing Flask app."""
    @app.get("/models/info")
    def model_info():
        try:
            return jsonify(build_model_info(report_dir)), 200
        except FileNotFoundError:
            return jsonify({"error": "Model metrics are not available yet"}), 404
        except (ValueError, KeyError, TypeError):
            logger.warning("Model metric files are malformed", exc_info=True)
            return jsonify({"error": "Model metric data is invalid"}), 500
    return app
