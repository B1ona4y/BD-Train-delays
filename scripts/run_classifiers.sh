#!/usr/bin/env bash
# Train the delay-growth classifiers (src/models/classification/train_classifiers.py) for every prediction horizon k.
#
# Needs the features of every k first: bash scripts/run_horizons.sh
# Run from the repository root, with the containers up:
#   bash scripts/run_classifiers.sh            # k = 1 2 3 5 10
#   bash scripts/run_classifiers.sh 3          # only the listed k
#
# Output per k: data/horizons/k<k>/classifier/ (models, validation predictions, classifier_metrics.json)
# Afterwards write the comparison into docs/classifiers.md (on the host, needs pandas):
#   python src/models/classification/summarize_classifiers.py
set -euo pipefail

HORIZONS=("$@")
if [ ${#HORIZONS[@]} -eq 0 ]; then
  HORIZONS=(1 2 3 5 10)
fi

SUBMIT=(docker compose exec -T jupyter /opt/spark/bin/spark-submit --master spark://spark-master:7077)

for k in "${HORIZONS[@]}"; do
  if [ ! -d "data/horizons/k$k/features.parquet" ]; then
    echo "Missing data/horizons/k$k/features.parquet: run scripts/run_horizons.sh $k first" >&2
    exit 1
  fi
  echo "================ Classifiers, horizon k=$k ================"
  mkdir -p "data/horizons/k$k/classifier"
  chmod 777 "data/horizons/k$k/classifier"
  "${SUBMIT[@]}" /opt/project/src/models/classification/train_classifiers.py \
    --input "/opt/project/data/horizons/k$k/features.parquet" \
    --output-dir "/opt/project/data/horizons/k$k/classifier"
done

echo "Done. Now run: python src/models/classification/summarize_classifiers.py"
