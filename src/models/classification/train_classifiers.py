"""Train classifiers for the risk that the delay grows: "will the train lose >= X more minutes by stop N+k?".

The regression in train_models.py could not beat the baseline "the delay will not change"
(see docs/horizons.md). Here the question is different (see docs/problem_framing.md):
  event = arrival delay at N+k - current delay >= threshold   (default thresholds: 3 and 5 min)
The model gives a probability of this event for every train leaving stop N.

Same features, preprocessing and date split as train_models.py: fit days before VALIDATION_START,
validation from VALIDATION_START until TEST_START. Rows from TEST_START on are always dropped.

Models (Spark MLlib): Logistic Regression, Random Forest, GBT.
Compared on the validation days with:
  - a random guess: PR-AUC = share of events;
  - simple rules: one feature used as the risk score, e.g. edge_share_gain_3min
    ("on this segment trains often lose 3+ minutes").
Metrics: PR-AUC (main, the events are rare), ROC-AUC, precision at a fixed recall,
Brier score and a calibration table (does "25%" really happen in about 25% of cases?).

Run inside the Spark/Jupyter container, from the repository root, e.g. for horizon k = 3:
  docker compose exec jupyter /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
    /opt/project/src/models/classification/train_classifiers.py \
    --input /opt/project/data/horizons/k3/features.parquet \
    --output-dir /opt/project/data/horizons/k3/classifier

Outputs (in --output-dir), for every threshold X:
  grow_<X>min/<model>_pipeline/                    fitted pipelines
  grow_<X>min/validation_predictions.parquet       probability of every model + rule scores per row
  classifier_metrics.json                          all metrics, rules, calibration, parameters

These are validation results for model selection, not final test results.

--final is the one-time check of the chosen model on the test days: the model is trained on
all days before TEST_START (fit + validation) and evaluated on TEST_START and later, also per day.
Outputs are then named test_predictions.parquet and test_metrics.json. Choose everything
(horizon, model, thresholds, parameters) on the validation day first, and run --final once:
  docker compose exec jupyter /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
    /opt/project/src/models/classification/train_classifiers.py --final --models gbt --rule edge_share_gain_3min \
    --input /opt/project/data/horizons/k3/features.parquet \
    --output-dir /opt/project/data/horizons/k3/classifier_test
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F

from common.split_dates import VALIDATION_START, TEST_START
from etl.build_features import TARGET
from models.preprocessing import (CHANGE_LABEL, CURRENT_DELAY, MODEL_INPUTS, prepare_features,
                                  preprocessing_stages)

MODEL_NAMES = ("logistic_regression", "random_forest", "gbt")
LABELS = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest", "gbt": "GBT"}
# Single features used as a risk score without any model. Higher value = higher risk.
RULES = [
    "edge_share_gain_3min",       # share of trains that lost 3+ min on this segment on earlier days
    "edge_typical_delay_change",  # average minutes lost on this segment on earlier days
    "path_chance_any_gain_3min",  # chance to lose 3+ min on at least one single hop N..N+k
    "path_max_share_gain_3min",   # share of trains that lost 3+ min on the worst single hop
    "edge_recent_delay_change",   # minutes lost on this segment by other trains in the last hour
    "prev_hop_delay_change",      # minutes this train lost on the previous hop
    "delay_change_3_stops",       # minutes this train lost over the last 3 hops
]
EVENT = "event"
WEIGHT = "weight"
ROW_ID = "row_id"
KEYS = ["service_date", "trip_id", "stop_sequence"]
# Rows per Spark partition of the fit and evaluated rows. build_features.py writes a few large
# files (about 380,000 rows each with 66 days), one task per file. The Imputer (median) keeps a
# sample of every numeric column per partition, so large partitions run out of executor memory
# (Java heap space). Smaller parts do not.
ROWS_PER_PARTITION = 25_000
# The fit and evaluated rows are cached on disk, not in memory: with 66 days (about 5 million rows)
# the cache filled the executor memory that the Imputer and the models need.
# The models keep their own compact copy of the training rows in memory.
CACHE_LEVEL = StorageLevel.DISK_ONLY
# Bins of predicted probability for the calibration table.
CALIBRATION_EDGES = [0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0]


# ---------- metrics (numpy, on the validation rows collected to the driver) ----------

def _curve(y, score):
    """Cumulative true/false positives at every distinct score, from the highest score down."""
    order = np.argsort(-score, kind="mergesort")
    y, score = y[order], score[order]
    # Equal scores form one threshold: the rows with a tie are taken together.
    last_of_each = np.r_[np.flatnonzero(np.diff(score)), len(y) - 1]
    tp = np.cumsum(y)[last_of_each]
    fp = last_of_each + 1 - tp
    return tp, fp


def binary_metrics(y, score, recall_target):
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    positives, negatives = int(y.sum()), int(len(y) - y.sum())
    if positives == 0 or negatives == 0:
        raise ValueError("Validation needs both events and non-events")
    tp, fp = _curve(y, score)
    precision = tp / (tp + fp)
    recall = tp / positives
    # Average precision (PR-AUC), the same definition as scikit-learn's average_precision_score.
    pr_auc = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    tpr, fpr = np.r_[0.0, recall], np.r_[0.0, fp / negatives]
    roc_auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    reached = recall >= recall_target
    return {
        "rows": len(y),
        "events": positives,
        "event_rate": positives / len(y),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "pr_auc_lift": pr_auc / (positives / len(y)),
        f"precision_at_recall_{recall_target:g}": float(precision[reached].max()) if reached.any() else 0.0,
    }


def calibration(y, probability):
    """For every bin of predicted probability: how often the event really happened."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(probability, dtype=np.float64)
    rows = []
    for low, high in zip(CALIBRATION_EDGES[:-1], CALIBRATION_EDGES[1:]):
        mask = (p >= low) & ((p < high) if high < 1.0 else (p <= high))
        if mask.any():
            rows.append({"bin": f"{low:.2f}-{high:.2f}", "rows": int(mask.sum()),
                         "mean_predicted": float(p[mask].mean()), "observed_rate": float(y[mask].mean())})
    return {"brier": float(np.mean((p - y) ** 2)), "bins": rows}


# ---------- models ----------

def build_model(name, args, weighted):
    common = {"featuresCol": "features", "labelCol": EVENT}
    if weighted:
        common["weightCol"] = WEIGHT
    if name == "logistic_regression":
        estimator = LogisticRegression(maxIter=args.lr_max_iter, regParam=args.lr_reg_param,
                                       elasticNetParam=0.0, **common)
        return Pipeline(stages=preprocessing_stages(one_hot=True) + [estimator])
    if name == "random_forest":
        estimator = RandomForestClassifier(numTrees=args.rf_num_trees, maxDepth=args.rf_max_depth,
                                           minInstancesPerNode=args.min_instances, maxBins=args.max_bins,
                                           seed=args.seed, **common)
        return Pipeline(stages=preprocessing_stages(one_hot=False) + [estimator])
    if name == "gbt":
        estimator = GBTClassifier(maxIter=args.gbt_max_iter, maxDepth=args.gbt_max_depth,
                                  stepSize=args.gbt_step_size, subsamplingRate=args.gbt_subsampling_rate,
                                  featureSubsetStrategy=args.gbt_feature_subset,
                                  minInstancesPerNode=args.min_instances,
                                  cacheNodeIds=args.gbt_cache_node_ids,
                                  maxBins=args.max_bins, seed=args.seed, **common)
        return Pipeline(stages=preprocessing_stages(one_hot=False) + [estimator])
    raise ValueError(f"Unsupported model: {name}")


def add_event(df, threshold, weights, last_fit_day=None, half_life=None):
    """Label 1 if the delay grows by at least `threshold` minutes until stop N+k, and a row weight.

    The weight is the class weight; with `half_life` (days) it is also halved every `half_life` days
    before `last_fit_day`, so recent days count more. Days after `last_fit_day` get the full weight.
    """
    df = df.withColumn(EVENT, (F.col(CHANGE_LABEL) >= threshold).cast("double"))
    w_event, w_other = weights
    weight = F.when(F.col(EVENT) == 1.0, F.lit(w_event)).otherwise(F.lit(w_other))
    if half_life:
        age = F.greatest(F.datediff(F.lit(last_fit_day), F.col("service_date")), F.lit(0))
        weight = weight * F.pow(F.lit(0.5), age / F.lit(float(half_life)))
    return df.withColumn(WEIGHT, weight)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="/opt/project/data/clean/train.parquet",
                        help="features.parquet or train.parquet of one horizon; test days are dropped")
    parser.add_argument("--output-dir", default="/opt/project/data/classifier")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[3.0, 5.0],
                        help="Event: the delay grows by at least this many minutes until stop N+k")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="none",
                        help="balanced gives the rare events more weight. It can help ranking, "
                             "but the probabilities are then too high (worse calibration)")
    parser.add_argument("--rule", choices=RULES, default=None,
                        help="Compare with this rule instead of the best one on the evaluated days")
    parser.add_argument("--final", action="store_true",
                        help="Train on all days before TEST_START and evaluate on the test days (run once)")
    parser.add_argument("--recall", type=float, default=0.3,
                        help="Report the precision when this share of the events is caught")
    parser.add_argument("--lr-max-iter", type=int, default=100)
    parser.add_argument("--lr-reg-param", type=float, default=0.001)
    parser.add_argument("--rf-num-trees", type=int, default=50)
    parser.add_argument("--rf-max-depth", type=int, default=8)
    parser.add_argument("--gbt-max-iter", type=int, default=50)
    parser.add_argument("--gbt-max-depth", type=int, default=5)
    parser.add_argument("--gbt-step-size", type=float, default=0.1)
    parser.add_argument("--gbt-subsampling-rate", type=float, default=1.0,
                        help="Share of the fit rows drawn for every GBT tree (1.0 = all rows)")
    parser.add_argument("--gbt-feature-subset", default="all",
                        help="Features tried at every GBT split: all, sqrt, log2, onethird, "
                             "a share such as 0.5, or a number of features")
    parser.add_argument("--gbt-cache-node-ids", action="store_true",
                        help="MLlib keeps the tree node of every row between the levels of a tree "
                             "instead of finding it again (the same model)")
    parser.add_argument("--date-half-life", type=float, default=None,
                        help="Days: the weight of a fit row halves every this many days before the "
                             "last fit day, so recent days count more (default: all days equal)")
    parser.add_argument("--min-instances", type=int, default=20,
                        help="Smallest number of rows in a tree leaf (trees only)")
    parser.add_argument("--max-bins", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed of the trees (Random Forest; GBT only with row or feature subsets)")
    args = parser.parse_args()
    if not 0 < args.recall <= 1:
        parser.error("--recall must be in (0, 1]")

    spark = (SparkSession.builder.appName("TrainDelays-Growth-Classifiers")
             .master(os.environ.get("SPARK_MASTER", "local[*]"))
             .config("spark.sql.session.timeZone", "UTC")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    # GBT builds its trees one after another, and the plan of its training predictions gets one more
    # step with every tree. MLlib cuts this plan every checkpointInterval (10) trees, but only when a
    # checkpoint directory is set. Without it every task carried all earlier trees (6 MB per task
    # with 100 trees) and every new tree took longer. Spark warns that the directory is local:
    # it works here because all containers share data/. Deleted at the end.
    checkpoint_dir = Path(args.output_dir) / "_checkpoints"
    spark.sparkContext.setCheckpointDir(str(checkpoint_dir))
    started = time.monotonic()

    try:
        data = spark.read.parquet(args.input)
        if args.final:
            # Final check: train on fit + validation days, evaluate on the test days.
            split_name = "test"
            is_validation = F.col("service_date") >= F.lit(TEST_START)
        else:
            # Same rule as the split in notebooks/split_train_test.ipynb: test days are never read.
            split_name = "validation"
            data = data.filter(F.col("service_date") < F.lit(TEST_START))
            is_validation = F.col("service_date") >= F.lit(VALIDATION_START)
        # From here on, "validation" means the evaluated days: the test days with --final.
        data = prepare_features(data).withColumn(ROW_ID, F.monotonically_increasing_id())
        # Only the columns used below go to the cache on disk: prepare_features keeps every input
        # column and adds a numeric copy of each feature.
        data = data.select(*dict.fromkeys([ROW_ID, *KEYS, CURRENT_DELAY, CHANGE_LABEL, *RULES, *MODEL_INPUTS]))
        data = data.repartition(max(1, -(-data.count() // ROWS_PER_PARTITION)))
        fit = data.filter(~is_validation).persist(CACHE_LEVEL)
        validation = data.filter(is_validation).persist(CACHE_LEVEL)
        fit_rows, validation_rows = fit.count(), validation.count()
        if not fit_rows or not validation_rows:
            raise ValueError(f"Missing training or {split_name} rows, check split_dates.py and --input")
        fit_days = fit.agg(F.min("service_date"), F.max("service_date")).first()
        eval_days = validation.agg(F.min("service_date"), F.max("service_date")).first()
        print(f"Input: {args.input}")
        print(f"Training days {fit_days[0]} - {fit_days[1]}: {fit_rows:,} rows")
        print(f"Evaluated ({split_name}) days {eval_days[0]} - {eval_days[1]}: {validation_rows:,} rows")
        print(f"Rows prepared in {(time.monotonic() - started) / 60:.1f} min")

        # Rules: an empty value gets the median of the fit days, so every row has a score.
        rule_fill = dict(zip(RULES, fit.approxQuantile(RULES, [0.5], 0.001)))
        rule_fill = {name: (values[0] if values else 0.0) for name, values in rule_fill.items()}

        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        results = {
            "task": "classification: delay at N+k - current delay >= threshold",
            "split": split_name,
            "input": args.input,
            "validation_start": str(VALIDATION_START),
            "test_start": str(TEST_START),
            "training_days": [str(fit_days[0]), str(fit_days[1])],
            "evaluated_days": [str(eval_days[0]), str(eval_days[1])],
            "fit_rows": fit_rows,
            "validation_rows": validation_rows,
            "target": TARGET,
            "class_weight": args.class_weight,
            "date_half_life_days": args.date_half_life,
            "seed": args.seed,
            "recall_for_precision": args.recall,
            "rule_fill_values": rule_fill,
            "model_parameters": {
                "logistic_regression": {"max_iter": args.lr_max_iter, "reg_param": args.lr_reg_param},
                "random_forest": {"num_trees": args.rf_num_trees, "max_depth": args.rf_max_depth,
                                  "min_instances_per_node": args.min_instances, "max_bins": args.max_bins},
                "gbt": {"max_iter": args.gbt_max_iter, "max_depth": args.gbt_max_depth,
                        "step_size": args.gbt_step_size, "subsampling_rate": args.gbt_subsampling_rate,
                        "feature_subset_strategy": args.gbt_feature_subset,
                        "cache_node_ids": args.gbt_cache_node_ids,
                        "min_instances_per_node": args.min_instances, "max_bins": args.max_bins},
            },
            "thresholds": {},
        }

        for threshold in args.thresholds:
            name = f"grow_{threshold:g}min"
            (output / name).mkdir(parents=True, exist_ok=True)
            print(f"\n========== Event: delay grows by >= {threshold:g} min ({name}) ==========")
            fit_events = fit.filter(F.col(CHANGE_LABEL) >= threshold).count()
            if fit_events == 0:
                raise ValueError(f"No events >= {threshold} min on the fit days")
            if args.class_weight == "balanced":
                weights = (fit_rows / (2 * fit_events), fit_rows / (2 * (fit_rows - fit_events)))
            else:
                weights = (1.0, 1.0)
            fit_t = add_event(fit, threshold, weights, fit_days[1], args.date_half_life)
            validation_t = add_event(validation, threshold, weights, fit_days[1], args.date_half_life)
            print(f"Fit event rate: {fit_events / fit_rows:.2%}")

            # Collect the validation labels and rule scores once: about 100,000 small rows.
            collected = (validation_t
                         .select(ROW_ID, *KEYS, CURRENT_DELAY, F.col(CHANGE_LABEL).alias("delay_change"),
                                 EVENT, *[F.coalesce(F.col(r).cast("double"), F.lit(rule_fill[r])).alias(r)
                                          for r in RULES])
                         .toPandas().set_index(ROW_ID))
            y = collected[EVENT].to_numpy()

            block = {"fit_event_rate": fit_events / fit_rows, "weights": {"event": weights[0], "other": weights[1]},
                     "random_guess": {"pr_auc": float(y.mean()), "roc_auc": 0.5},
                     "rules": {}, "models": {}}
            for rule in RULES:
                block["rules"][rule] = binary_metrics(y, collected[rule].to_numpy(), args.recall)
            # With --rule the rule is fixed in advance (chosen on the validation day), so the test
            # days are not used to pick it. Otherwise the best rule on the evaluated days is used.
            best_rule = args.rule or max(block["rules"], key=lambda r: block["rules"][r]["pr_auc"])
            block["best_rule"] = best_rule

            for model_name in args.models:
                print(f"Training {LABELS[model_name]}...")
                weighted = args.class_weight == "balanced" or bool(args.date_half_life)
                model_started = time.monotonic()
                fitted = build_model(model_name, args, weighted).fit(fit_t)
                train_minutes = (time.monotonic() - model_started) / 60
                print(f"{LABELS[model_name]} trained in {train_minutes:.1f} min")
                scored = (fitted.transform(validation_t)
                          .select(ROW_ID, vector_to_array("probability")[1].alias("p"))
                          .toPandas().set_index(ROW_ID)["p"])
                if len(scored) != len(collected) or scored.isna().any():
                    raise ValueError(f"{model_name}: expected {len(collected)} probabilities, got {len(scored)}")
                probability = scored.reindex(collected.index)
                collected[f"p_{model_name}"] = probability
                metrics = binary_metrics(y, probability.to_numpy(), args.recall)
                metrics["calibration"] = calibration(y, probability.to_numpy())
                metrics["train_minutes"] = train_minutes
                block["models"][model_name] = metrics
                fitted.write().overwrite().save(str(output / name / f"{model_name}_pipeline"))

            # Per evaluated day: are the results stable from day to day?
            block["per_day"] = {}
            for day, part in collected.groupby("service_date"):
                y_day = part[EVENT].to_numpy()
                if 0 < y_day.sum() < len(y_day):
                    block["per_day"][str(day)] = {
                        "rule": binary_metrics(y_day, part[best_rule].to_numpy(), args.recall),
                        "models": {m: binary_metrics(y_day, part[f"p_{m}"].to_numpy(), args.recall)
                                   for m in block["models"]},
                    }

            collected.reset_index(drop=True).to_parquet(output / name / f"{split_name}_predictions.parquet",
                                                        index=False)
            results["thresholds"][name] = block

            key = f"precision_at_recall_{args.recall:g}"
            rows = [("Random guess", block["random_guess"]["pr_auc"], 0.5, float("nan"))]
            rows.append((f"Rule: {best_rule}", block["rules"][best_rule]["pr_auc"],
                         block["rules"][best_rule]["roc_auc"], block["rules"][best_rule][key]))
            rows += [(LABELS[m], v["pr_auc"], v["roc_auc"], v[key]) for m, v in block["models"].items()]
            print(f"\n{split_name.capitalize()}, event rate {y.mean():.2%} ({int(y.sum()):,} events):")
            print(f"  {'scorer':42} {'PR-AUC':>7} {'ROC-AUC':>8} {'P@R=' + format(args.recall, 'g'):>8}")
            for label, pr, roc, prec in rows:
                print(f"  {label:42} {pr:7.3f} {roc:8.3f} {prec:8.3f}")
            for m, v in block["models"].items():
                print(f"  {LABELS[m]} Brier={v['calibration']['brier']:.4f}; calibration "
                      + ", ".join(f"{b['bin']}: {b['mean_predicted']:.3f}->{b['observed_rate']:.3f} (n={b['rows']})"
                                  for b in v["calibration"]["bins"]))
            if len(block["per_day"]) > 1:
                print(f"  Per day (PR-AUC; rule {best_rule}):")
                for day, d in block["per_day"].items():
                    print(f"    {day}: event rate {d['rule']['event_rate']:.2%}, rule {d['rule']['pr_auc']:.3f}, "
                          + ", ".join(f"{LABELS[m]} {v['pr_auc']:.3f}" for m, v in d["models"].items()))

        metrics_file = "test_metrics.json" if args.final else "classifier_metrics.json"
        (output / metrics_file).write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved classifiers, {split_name} predictions and metrics to {output}")
        fit.unpersist()
        validation.unpersist()
    finally:
        spark.stop()
        shutil.rmtree(checkpoint_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
