"""Preparation of the features that every model uses (regression and classification).

prepare_features: adds the current delay, the change label and numeric copies of the features,
  and drops rows without the current delay or the target.
preprocessing_stages: the first stages of every MLlib Pipeline (fitted on the training rows only):
  StringIndexer for the categories, Imputer (median) for empty numbers, optional OneHotEncoder
  (for linear models), VectorAssembler.
"""

from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.sql import functions as F

from etl.build_features import NUMERIC_FEATURES, TARGET

CATEGORICAL_COLUMNS = ["route_base", "carrier"]
CURRENT_DELAY = "current_delay"
CHANGE_LABEL = "label"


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
