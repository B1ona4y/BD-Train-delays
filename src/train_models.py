"""Train initial Linear Regression, Random Forest and GBT models on fit days.

Each model predicts a change in delay. The absolute arrival-delay prediction
is the current departure/arrival delay plus the predicted change. Every model
is evaluated on the same validation dates and rows. The test data is not read.

Run inside the Spark/Jupyter container, from the repository root:
  PYTHONPATH=/opt/project/src /opt/spark/bin/spark-submit src/train_models.py

--input trains on another file, e.g. features.parquet of one horizon (scripts/run_horizons.sh).
Rows from TEST_START on are always dropped, so the test days are never read.

Outputs:
  data/model/linear_regression_pipeline/
  data/model/random_forest_pipeline/
  data/model/gbt_pipeline/
  data/model/validation_metrics.json
  data/model/validation_predictions_<model>.parquet/

These are validation results for model selection, not final test results.
"""

import argparse
import json
import os
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import SparkSession, functions as F

from build_features import NUMERIC_FEATURES, TARGET
from split_dates import VALIDATION_START, TEST_START

CATEGORICAL_COLUMNS = ["route_base", "carrier"]
CURRENT_DELAY = "current_delay"
CHANGE_LABEL = "label"
MODEL_NAMES = ("linear_regression", "random_forest", "gbt")


def prepare_features(df):
    current_delay = F.coalesce(
        F.col("departure_delay_min"), F.col("arrival_delay_min")
    ).cast("double")
    df = df.withColumn(CURRENT_DELAY, current_delay)
    df = df.filter(F.col(CURRENT_DELAY).isNotNull() & F.col(TARGET).isNotNull())
    for name in CATEGORICAL_COLUMNS:
        df = df.withColumn(name, F.coalesce(F.col(name).cast("string"), F.lit("unknown")))
    for name in NUMERIC_FEATURES:
        df = df.withColumn(f"{name}_num", F.col(name).cast("double"))
    return df.withColumn(CHANGE_LABEL, F.col(TARGET) - F.col(CURRENT_DELAY))


def preprocessing_stages(one_hot: bool):
    indexed = [f"{name}_index" for name in CATEGORICAL_COLUMNS]
    numeric_input = [f"{name}_num" for name in NUMERIC_FEATURES]
    filled = [f"{name}_filled" for name in NUMERIC_FEATURES]
    stages = [
        StringIndexer(
            inputCols=CATEGORICAL_COLUMNS,
            outputCols=indexed,
            handleInvalid="keep",
        ),
        Imputer(inputCols=numeric_input, outputCols=filled, strategy="median"),
    ]
    if one_hot:
        encoded = [f"{name}_encoded" for name in CATEGORICAL_COLUMNS]
        stages.append(OneHotEncoder(inputCols=indexed, outputCols=encoded,
                                    handleInvalid="keep"))
        assembled = encoded + filled
    else:
        assembled = indexed + filled
    stages.append(VectorAssembler(inputCols=assembled, outputCol="features"))
    return stages


def evaluate(df, prediction_col: str) -> dict:
    evaluator = RegressionEvaluator(labelCol=TARGET, predictionCol=prediction_col)
    return {
        metric: float(evaluator.setMetricName(metric).evaluate(df))
        for metric in ("mae", "rmse", "r2")
    }


def build_model(name: str, args):
    if name == "linear_regression":
        estimator = LinearRegression(
            featuresCol="features", labelCol=CHANGE_LABEL,
            maxIter=args.lr_max_iter, regParam=args.lr_reg_param,
            elasticNetParam=0.0,
        )
        return Pipeline(stages=preprocessing_stages(one_hot=True) + [estimator])
    if name == "random_forest":
        estimator = RandomForestRegressor(
            featuresCol="features", labelCol=CHANGE_LABEL,
            numTrees=args.rf_num_trees, maxDepth=args.rf_max_depth,
            maxBins=args.max_bins, seed=42,
        )
        return Pipeline(stages=preprocessing_stages(one_hot=False) + [estimator])
    if name == "gbt":
        estimator = GBTRegressor(
            featuresCol="features", labelCol=CHANGE_LABEL,
            maxIter=args.gbt_max_iter, maxDepth=args.gbt_max_depth,
            maxBins=args.max_bins, seed=42,
        )
        return Pipeline(stages=preprocessing_stages(one_hot=False) + [estimator])
    raise ValueError(f"Unsupported model: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="/opt/project/data/clean")
    parser.add_argument("--input", default=None,
                        help="Parquet to train on (default: <data-dir>/train.parquet). "
                             "May also be features.parquet: test days are dropped here")
    parser.add_argument("--output-dir", default="/opt/project/data/model")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES,
                        default=list(MODEL_NAMES),
                        help="Model(s) to train. All three on default")
    parser.add_argument("--lr-max-iter", type=int, default=30)
    parser.add_argument("--lr-reg-param", type=float, default=0.1)
    parser.add_argument("--rf-num-trees", type=int, default=30)
    parser.add_argument("--rf-max-depth", type=int, default=5)
    parser.add_argument("--gbt-max-iter", type=int, default=20)
    parser.add_argument("--gbt-max-depth", type=int, default=4)
    parser.add_argument("--max-bins", type=int, default=200)
    args = parser.parse_args()

    spark = (SparkSession.builder.appName("TrainDelays-Model-Comparison")
             .master(os.environ.get("SPARK_MASTER", "local[*]"))
             .config("spark.sql.session.timeZone", "UTC")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    try:
        source = args.input or f"{args.data_dir}/train.parquet"
        # Same rule as the split in notebooks/model.ipynb: test days are never read.
        # For train.parquet this changes nothing, for features.parquet it drops the test days.
        train = (spark.read.parquet(source)
                 .filter(F.col("service_date") < F.lit(TEST_START)))
        if train.limit(1).count() == 0:
            raise ValueError(f"No rows before {TEST_START} in {source}")
        print(f"Input: {source}")

        fit = prepare_features(train.filter(F.col("service_date") < F.lit(VALIDATION_START)))
        validation = prepare_features(train.filter(F.col("service_date") >= F.lit(VALIDATION_START)))
        fit_rows, validation_rows = fit.count(), validation.count()
        if not fit_rows or not validation_rows:
            raise ValueError("Missing fit or validation rows, check split_dates.py and train.parquet")
        validation_days = validation.agg(F.min("service_date"), F.max("service_date")).first()
        print(f"Fit rows: {fit_rows:,}; validation rows: {validation_rows:,}")
        print(f"Validation dates: {validation_days[0]} to {validation_days[1]}")

        baseline_scores = evaluate(validation, CURRENT_DELAY)
        print(f"Baseline: {baseline_scores}")

        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        scores = {"baseline": baseline_scores}
        comparison = [{"model": "Baseline", **baseline_scores}]
        parameters = {
            "linear_regression": {"max_iter": args.lr_max_iter, "reg_param": args.lr_reg_param},
            "random_forest": {"num_trees": args.rf_num_trees, "max_depth": args.rf_max_depth,
                              "max_bins": args.max_bins},
            "gbt": {"max_iter": args.gbt_max_iter, "max_depth": args.gbt_max_depth,
                    "max_bins": args.max_bins},
        }
        labels = {"linear_regression": "Linear Regression",
                  "random_forest": "Random Forest", "gbt": "GBT"}

        for name in args.models:
            print(f"\nTraining {labels[name]}...")
            fitted = build_model(name, args).fit(fit)
            scored = (fitted.transform(validation)
                      .withColumn("predicted_delay", F.col(CURRENT_DELAY) + F.col("prediction")))
            model_scores = evaluate(scored, "predicted_delay")
            scores[name] = model_scores
            comparison.append({"model": labels[name], **model_scores})
            print(f"{labels[name]}: {model_scores}")

            fitted.write().overwrite().save(str(output / f"{name}_pipeline"))
            (scored.select("service_date", "trip_id", "stop_sequence", TARGET,
                           CURRENT_DELAY, F.col("predicted_delay").alias("prediction"))
             .write.mode("overwrite")
             .parquet(str(output / f"validation_predictions_{name}.parquet")))

        metrics = {
            "split": "validation",
            "validation_start": str(VALIDATION_START),
            "test_start": str(TEST_START),
            "fit_rows": fit_rows,
            "validation_rows": validation_rows,
            "target": TARGET,
            "baseline": baseline_scores,
            "model_parameters": {name: parameters[name] for name in args.models},
            "models": comparison,
        }
        metrics.update({name: scores[name] for name in args.models})
        (output / "validation_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("\nValidation comparison:")
        for row in comparison:
            print(f"  {row['model']:18} MAE={row['mae']:.4f}  "
                  f"RMSE={row['rmse']:.4f}  R2={row['r2']:.4f}")
        print(f"Saved validation models, predictions and metrics to {output}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
