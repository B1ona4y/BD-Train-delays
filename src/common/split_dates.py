"""Dates of the train / validation / test split. Change them only here.

  fit         days before VALIDATION_START            training model variants
  validation  from VALIDATION_START to TEST_START     comparing the variants
  test        TEST_START and later                     the final check only
  train       fit + validation                         training the final model

Used by:
  src/etl/build_features.py   the edge history is learned only from the fit days (FIT_END)
  notebooks/split_train_test.ipynb   the split itself

After changing a date, rerun step 5 (build_features.py) and the notebook.
Why the split is by date: docs/decisions.md, decision 2.
"""

from datetime import date, timedelta

# First day of validation. Several days are allowed: all days until TEST_START.
VALIDATION_START = date(2026, 11, 26)
# First day of the test.
TEST_START = date(2026, 11, 29)

# Last fit day. Validation and test days are never used to build features.
FIT_END = VALIDATION_START - timedelta(days=1)

if not VALIDATION_START < TEST_START:
    raise ValueError("VALIDATION_START must be earlier than TEST_START")
