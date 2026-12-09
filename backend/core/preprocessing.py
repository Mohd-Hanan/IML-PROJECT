"""Fixed four-feature preprocessing used by the legacy dashboard."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.preprocessing import LabelEncoder, StandardScaler

NUMERIC_COLUMNS = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
FEATURE_COLUMNS = ["Gender", *NUMERIC_COLUMNS]


def clean_customers(raw: pd.DataFrame) -> pd.DataFrame:
    """Copy and clean rows as in the dashboard; reject missing columns or <10 rows."""
    missing = [name for name in FEATURE_COLUMNS if name not in raw.columns]
    if missing:
        raise ValueError("Your file is missing column(s): " + ", ".join(missing))

    data = raw.copy()
    for name in NUMERIC_COLUMNS:
        data[name] = pd.to_numeric(data[name], errors="coerce")
    data = data.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    if len(data) < 10:
        raise ValueError("At least 10 valid customer rows are needed to find segments.")
    data["Gender"] = data["Gender"].astype(str).str.strip().str.title()
    return data


def scale_features(customers: pd.DataFrame) -> NDArray[np.float64]:
    """Encode cleaned gender labels and standardize all four features in legacy order."""
    gender = LabelEncoder().fit_transform(customers["Gender"])
    numeric = customers[NUMERIC_COLUMNS].to_numpy(dtype=float)
    return StandardScaler().fit_transform(np.column_stack([gender, numeric]))
