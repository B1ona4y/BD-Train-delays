#!/usr/bin/env bash
# Compare prediction horizons: for every k build pairs N -> N+k, features, and train the models.
#
# Run from the repository root, with the containers up and clean_data.py already done:
#   bash scripts/run_horizons.sh            # k = 1 2 3 5 10
#   bash scripts/run_horizons.sh 1 3        # only the listed k
#
# Every k gets its own folder, so the main pipeline in data/clean and data/model is not touched:
#   data/horizons/k<k>/stop_pairs.parquet
#   data/horizons/k<k>/features.parquet
#   data/horizons/k<k>/model/validation_metrics.json, validation_predictions_<model>.parquet
#
# Afterwards write the comparison into docs/horizons.md (on the host, needs pandas + pyarrow):
#   python src/models/regression/summarize_horizons.py
set -euo pipefail

HORIZONS=("$@")
if [ ${#HORIZONS[@]} -eq 0 ]; then
  HORIZONS=(1 2 3 5 10)
fi

SUBMIT=(docker compose exec -T jupyter /opt/spark/bin/spark-submit --master spark://spark-master:7077)
ROOT=/opt/project/data/horizons

mkdir -p data/horizons
chmod 777 data/horizons

for k in "${HORIZONS[@]}"; do
  echo "================ Horizon k=$k ================"
  mkdir -p "data/horizons/k$k/model"
  chmod 777 "data/horizons/k$k" "data/horizons/k$k/model"
  dir="$ROOT/k$k"

  "${SUBMIT[@]}" /opt/project/src/etl/build_pairs.py \
    --horizon "$k" --output "$dir/stop_pairs.parquet"

  "${SUBMIT[@]}" /opt/project/src/etl/build_features.py \
    --pairs "$dir/stop_pairs.parquet" --output "$dir/features.parquet"

  "${SUBMIT[@]}" /opt/project/src/models/regression/train_models.py \
    --input "$dir/features.parquet" --output-dir "$dir/model"
done

echo "Done. Now run: python src/models/regression/summarize_horizons.py"
