"""Collect the results of scripts/run_horizons.sh into docs/horizons.md.

Run on the host from the repository root (needs pandas + pyarrow, e.g. from .venv):
  python src/models/regression/summarize_horizons.py

Reads data/horizons/k<k>/model/validation_metrics.json and validation_predictions_<model>.parquet.
Replaces the text between the RESULTS markers in docs/horizons.md; the rest of the file is kept.
All numbers are validation results (the test days are not used).
"""

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HORIZONS_DIR = ROOT / "data" / "horizons"
REPORT = ROOT / "docs" / "horizons.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"

MODELS = {"linear_regression": "Linear Regression", "random_forest": "Random Forest", "gbt": "GBT"}
# A hop where the delay changed by at most this many minutes counts as "no change".
NO_CHANGE_MIN = 0.5


def pct(model, baseline):
    """Change against the baseline in percent: minus = the model is better."""
    return (model - baseline) / baseline * 100 if baseline else math.nan


def table(rows, columns):
    head = "| " + " | ".join(columns) + " |"
    line = "|" + "|".join("---" for _ in columns) + "|"
    body = ["| " + " | ".join(str(row[c]) for c in columns) + " |" for row in rows]
    return "\n".join([head, line, *body])


def load_horizon(folder):
    k = int(folder.name[1:])
    metrics = json.loads((folder / "model" / "validation_metrics.json").read_text(encoding="utf-8"))
    target = metrics["target"]
    predictions = {}
    for key in MODELS:
        path = folder / "model" / f"validation_predictions_{key}.parquet"
        if key in metrics and path.exists():
            predictions[key] = pd.read_parquet(path, columns=[target, "current_delay", "prediction"])
    return k, metrics, target, predictions


def main():
    folders = sorted((p for p in HORIZONS_DIR.glob("k*")
                      if re.fullmatch(r"k\d+", p.name) and (p / "model" / "validation_metrics.json").exists()),
                     key=lambda p: int(p.name[1:]))
    if not folders:
        raise SystemExit(f"No results in {HORIZONS_DIR}. Run scripts/run_horizons.sh first.")

    data_rows, model_rows, best_rows, change_rows = [], [], [], []
    for folder in folders:
        k, metrics, target, predictions = load_horizon(folder)
        base = metrics["baseline"]

        any_predictions = next(iter(predictions.values()), None)
        if any_predictions is not None:
            change = (any_predictions[target] - any_predictions["current_delay"]).abs()
            no_change_share = f"{(change <= NO_CHANGE_MIN).mean() * 100:.1f}%"
            mean_change = f"{change.mean():.2f}"
        else:
            change, no_change_share, mean_change = None, "—", "—"

        data_rows.append({
            "k": k, "Fit rows": f"{metrics['fit_rows']:,}", "Validation rows": f"{metrics['validation_rows']:,}",
            f"Hops with change ≤ {NO_CHANGE_MIN} min": no_change_share,
            "Mean abs. change, min": mean_change,
            "Baseline MAE": f"{base['mae']:.3f}", "Baseline RMSE": f"{base['rmse']:.3f}",
        })

        best = None
        for key, name in MODELS.items():
            if key not in metrics:
                continue
            m = metrics[key]
            d_mae, d_rmse = pct(m["mae"], base["mae"]), pct(m["rmse"], base["rmse"])
            model_rows.append({
                "k": k, "Model": name, "MAE": f"{m['mae']:.3f}", "RMSE": f"{m['rmse']:.3f}",
                "R²": f"{m['r2']:.4f}", "MAE vs baseline": f"{d_mae:+.1f}%",
                "RMSE vs baseline": f"{d_rmse:+.1f}%",
            })
            if best is None or m["mae"] < metrics[best]["mae"]:
                best = key

        if best is not None:
            m = metrics[best]
            best_rows.append({
                "k": k, "Best model (by MAE)": MODELS[best],
                "MAE vs baseline": f"{pct(m['mae'], base['mae']):+.1f}%",
                "RMSE vs baseline": f"{pct(m['rmse'], base['rmse']):+.1f}%",
                "Beats baseline on MAE": "yes" if m["mae"] < base["mae"] else "no",
                "Beats baseline on RMSE": "yes" if m["rmse"] < base["rmse"] else "no",
            })

        # Where the models win or lose: hops where the delay stayed the same vs changed.
        if change is not None:
            unchanged = change <= NO_CHANGE_MIN
            row = {"k": k}
            first = next(iter(predictions.values()))
            for label, mask in [("unchanged", unchanged), ("changed", ~unchanged)]:
                actual = first.loc[mask, target]
                row[f"Baseline MAE, {label}"] = f"{(first.loc[mask, 'current_delay'] - actual).abs().mean():.3f}"
                for key, frame in predictions.items():
                    err = (frame.loc[mask, "prediction"] - frame.loc[mask, target]).abs().mean()
                    row[f"{MODELS[key]} MAE, {label}"] = f"{err:.3f}"
            change_rows.append(row)

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    parts = [
        f"_Generated by `src/models/regression/summarize_horizons.py` on {generated}. Validation day(s) only; "
        f"the test days were not used._",
        "### Data per horizon", table(data_rows, list(data_rows[0])),
        "### All models", table(model_rows, list(model_rows[0])) if model_rows else "_No models._",
        "Minus = the model is better than the baseline.",
        "### Best model per horizon", table(best_rows, list(best_rows[0])) if best_rows else "_No models._",
    ]
    if change_rows:
        columns = list(dict.fromkeys(c for row in change_rows for c in row))
        for row in change_rows:
            for c in columns:
                row.setdefault(c, "—")
        parts += [
            f"### MAE on hops where the delay stayed the same (|change| ≤ {NO_CHANGE_MIN} min) and changed",
            table(change_rows, columns),
        ]
    results = "\n\n".join(parts)

    text = REPORT.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit(f"{REPORT} must contain the markers {START} and {END}")
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    REPORT.write_text(f"{before}{START}\n{results}\n{END}{after}", encoding="utf-8")
    print(results)
    print(f"\nWritten to {REPORT}")


if __name__ == "__main__":
    main()
