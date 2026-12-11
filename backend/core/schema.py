"""In-memory CSV intake and feature validation."""

import csv
import io
import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

MAX_FILE_BYTES = 4_000_000
MAX_ROWS = 10_000
MAX_COLUMNS = 128
MIN_ROWS = 20
MISSING = {"", "na", "n/a", "nan", "null"}
ALIASES = {
    "income": ("income", "annual income", "annual income k", "salary"),
    "spending": ("spending", "spending score", "spending score 1 100", "spend score"),
    "age": ("age", "customer age", "age years"),
    "gender": ("gender", "sex"),
}


class IntakeLimitError(ValueError):
    """A CSV exceeds an intake limit."""


def read_csv(payload: bytes) -> pd.DataFrame:
    """Read a rectangular UTF-8 CSV, retaining header names and source row order."""
    if len(payload) > MAX_FILE_BYTES:
        raise IntakeLimitError(f"CSV files may contain at most {MAX_FILE_BYTES:,} bytes.")
    try:
        reader = csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
        headers = [field.strip() for field in next(reader, [])]
        if not headers:
            raise ValueError("The CSV is empty. Include a header and customer rows.")
        if len(headers) > MAX_COLUMNS:
            raise IntakeLimitError(f"Use at most {MAX_COLUMNS} columns.")
        if (len(set(h.casefold() for h in headers)) != len(headers)
                or any(not h or not any(c.isalpha() for c in h) for h in headers)):
            raise ValueError("Provide a unique name containing a letter for each column in the header.")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(headers):
                raise ValueError(f"CSV record ending on line {reader.line_num} has the wrong number of fields.")
            if len(rows) == MAX_ROWS:
                raise IntakeLimitError(f"Use at most {MAX_ROWS:,} customer rows.")
            fields = [field.strip() for field in row]
            rows.append([None if field.casefold() in MISSING else field for field in fields])
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError("Upload a UTF-8 CSV with correctly quoted, comma-separated fields.") from exc
    return pd.DataFrame(rows, columns=headers, dtype="string")


def words(header: str) -> str:
    """Normalize camel case, units and punctuation for header comparisons."""
    split = re.sub(r"([a-z])([A-Z])", r"\1 \2", header)
    return " ".join(re.findall(r"[a-z0-9]+", split.casefold()))


def suggest_mapping(headers: list[str]) -> dict[str, str | None]:
    """Assign the best matching header to each recognized role."""
    result = dict.fromkeys(ALIASES)
    candidates = []
    for header in headers:
        name = words(header)
        for role, aliases in ALIASES.items():
            scores = [SequenceMatcher(None, name, alias).ratio() for alias in aliases]
            if role in name.split():
                scores.append(0.95)
            score = max(scores)
            if score >= 0.80:
                candidates.append((score, role, header))
    for _, role, header in sorted(candidates, reverse=True):
        if result[role] is None and header not in result.values():
            result[role] = header
    return result


def prepare_features(values: pd.DataFrame, numeric_names: list[str], missing: str) -> tuple:
    """Clean the typed selection and return encoded rows, category lists and fill count."""
    cleaned = values.copy()
    imputed = 0
    if missing == "median":
        numeric = cleaned[numeric_names]
        imputed = int(numeric.isna().sum().sum())
        cleaned[numeric_names] = numeric.fillna(numeric.median())
    cleaned = cleaned.dropna()
    categories = {}
    for name in cleaned:
        if name not in numeric_names:
            categories[name] = cleaned[name].unique().tolist()
            cleaned[name] = cleaned[name].map({label: code for code, label in enumerate(categories[name])})

    return cleaned, categories, imputed


def prepare_dataset(
    data: pd.DataFrame, features: list[str] | None = None, missing: str = "drop",
    categorical_columns: list[str] | None = None, mapping_override: dict | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Profile all columns and evaluate eligibility on the cleaned feature selection."""
    if missing not in {"drop", "median"}:
        raise ValueError("Choose drop or median for missing values.")
    if features is not None and set(features).difference(data.columns):
        raise ValueError("Select feature names from the CSV header.")

    if categorical_columns and set(categorical_columns).difference(data.columns if features is None else features):
        raise ValueError("Categorical columns must belong to the feature selection.")

    mapping = suggest_mapping(list(data.columns))
    if mapping_override:
        mapping.update(mapping_override)
        assigned = [v for v in mapping.values() if v is not None]
        if len(set(assigned)) != len(assigned) or set(assigned).difference(data.columns):
            raise ValueError("Map each role to a distinct column in the CSV.")
    issues = []
    columns = {}
    eligible = []
    values = {}
    any_outlier = pd.Series(False, index=data.index)
    for name, raw in data.items():
        labels = raw.str.casefold()
        numbers = pd.to_numeric(raw, errors="coerce").astype(float)
        numbers = numbers.where(np.isfinite(numbers))
        observed = int(raw.count())
        numeric = name in [mapping[key] for key in ("age", "income", "spending")] or (
            observed > 0 and numbers.count() > observed / 2
        )
        if categorical_columns and name in categorical_columns:
            numeric = False
        series = numbers if numeric else labels
        unique = int(series.nunique())
        tokens = words(name).split()
        identifier = (
            bool({"id", "identifier", "uuid", "index"}.intersection(tokens))
            or name.casefold() in {"customerid", "userid", "accountid", "clientid"}
            or (not numeric and unique > 1 and unique == len(data))
        )
        invalid = observed - int(numbers.count()) if numeric else 0
        absent = len(raw) - observed
        outliers = 0
        if numeric and unique > 1 and not identifier:
            q1, q3 = numbers.quantile([0.25, 0.75])
            fence = 1.5 * (q3 - q1)
            mask = (numbers < q1 - fence) | (numbers > q3 + fence)
            any_outlier |= mask
            outliers = int(mask.sum())
        columns[name] = dict(dtype="numeric" if numeric else "categorical", missing=absent,
                             unique=unique, invalid_numeric=invalid, outliers=outliers,
                             is_id=bool(identifier))
        if absent:
            issues.append(f"{name} has {absent} missing values.")
        if invalid:
            issues.append(f"{name} has {invalid} non-numeric or non-finite values.")
        if unique < 2:
            issues.append(f"{name} is empty or constant and was excluded.")
        elif not identifier and (numeric or unique == 2):
            eligible.append(name)
            values[name] = series
        elif not identifier:
            issues.append(f"{name} has {unique} categories. Only binary categories can be selected.")

    selected = eligible if features is None else [name for name in eligible if name in features]
    if features and set(features).difference(selected):
        issues.append("Ineligible features were excluded from the selection.")
    numeric_names = [name for name in selected if columns[name]["dtype"] == "numeric"]
    cleaned, categories, imputed = prepare_features(
        pd.DataFrame({name: values[name] for name in selected}, index=data.index), numeric_names, missing
    )
    dropped = len(data) - len(cleaned)
    if dropped:
        issues.append(f"Dropped {dropped} rows with missing or invalid selected features.")
    if imputed:
        issues.append(f"Filled {imputed} numeric values with column medians.")
    sufficient_features = sum(cleaned[name].nunique() >= 2 for name in numeric_names) >= 2
    if not sufficient_features:
        issues.append("Select at least 2 usable numeric features with varying values after cleaning.")
    if len(cleaned) < MIN_ROWS:
        issues.append(f"At least {MIN_ROWS} usable customer rows are required.")
    duplicates = int(data.duplicated().sum())
    if duplicates:
        issues.append(f"Found {duplicates} duplicate rows. These rows were retained.")
    outlier_rows = int(any_outlier.sum())
    if outlier_rows:
        issues.append(f"Found {outlier_rows} rows with IQR outliers. RobustScaler is available.")
    report = dict(
        valid=bool(sufficient_features and len(cleaned) >= MIN_ROWS), row_count=len(data),
        columns=columns, suggested_mapping=mapping, issues=issues, features=selected,
        usable_rows=len(cleaned), dropped_rows=dropped, imputed_values=imputed,
        categories=categories, duplicate_rows=duplicates, outlier_rows=outlier_rows,
        scaler_options=["standard", "robust"], preview=data.head(10).to_dict("records"),
    )
    return report, cleaned


def validate(data: pd.DataFrame, features: list[str] | None = None, missing: str = "drop",
             categorical_columns: list[str] | None = None, mapping: dict | None = None) -> dict:
    """Return the intake report for the same feature matrix used by analysis."""
    report, _ = prepare_dataset(data, features, missing, categorical_columns, mapping)
    return report
