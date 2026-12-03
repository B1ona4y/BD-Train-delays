#!/usr/bin/env bash
# Pack the project to show the demo (README, steps 11-12) on another computer without training.
#
# The archive holds the files tracked by git (code, raw data, weather) and the results the demo reads.
# Run from the repository root, after committing:
#   bash scripts/pack_demo.sh                      # writes ../BD-Train-delays-demo-<date>.tar.gz
#   bash scripts/pack_demo.sh /path/to/demo.tar.gz
# On the other computer: tar -xzf <archive> && cd BD-Train-delays, then README "Demo on another computer".
set -euo pipefail

OUT=${1:-../BD-Train-delays-demo-$(date +%F).tar.gz}

RESULTS=(
  data/clean/clean_stops.parquet       # dashboard: historical analysis
  data/horizons/k3/features.parquet    # producer: the test-day events; scorer: their schema
  data/horizons/k3/classifier_test     # model for growth >= 3 min and the final check (Model tab)
  data/horizons/k3/classifier          # model for growth >= 5 min, alarm threshold, feature importance
)
for k in 1 2 5 10; do                  # comparison of the horizons (Model tab)
  RESULTS+=("data/horizons/k$k/classifier/classifier_metrics.json")
done

for path in "${RESULTS[@]}"; do
  if [ ! -e "$path" ]; then
    echo "Missing $path: run the steps of the README first" >&2
    exit 1
  fi
done

LIST=$(mktemp)
trap 'rm -f "$LIST"' EXIT
# Files in git that exist on disk (the working-tree version is packed), then the results.
git ls-files | while IFS= read -r f; do if [ -e "$f" ]; then printf '%s\n' "$f"; fi; done > "$LIST"
printf '%s\n' "${RESULTS[@]}" >> "$LIST"

tar -czf "$OUT" --transform 's,^,BD-Train-delays/,' --files-from "$LIST"
echo "Written $OUT ($(du -h "$OUT" | cut -f1))"
