import pandas as pd
from tools.paths import get_path


def load_csv(filename):

    if not filename.lower().endswith(".csv"):
        raise ValueError("Only CSV files are supported")

    path = get_path("input", filename)

    if not path.is_file():
        raise FileNotFoundError("CSV file not found")

    df = pd.read_csv(path, encoding="utf-8-sig")

    if df.empty:
        raise ValueError("CSV file is empty")

    return df


def format_preview(df, limit=10, offset=0):
    shown = df.iloc[offset:offset + limit]
    summary = f"Total result rows: {len(df)}. Showing {len(shown)}."
    if len(shown):
        summary += f" Result rows {offset + 1}–{offset + len(shown)}."
    if len(shown) < len(df):
        summary += " Preview only."
    return summary + "\n" + shown.to_string(index=False)


def preview_csv(filename):

    df = load_csv(filename)

    return format_preview(df, limit=5)


def describe_csv(filename):

    df = load_csv(filename)

    result = "DATASET INFORMATION\n"

    result += "Rows: " + str(df.shape[0]) + "\n"
    result += "Columns: " + str(df.shape[1]) + "\n\n"

    result += "COLUMN NAMES:\n"
    result += str(list(df.columns)) + "\n\n"

    result += "DATA TYPES:\n"
    result += df.dtypes.to_string() + "\n\n"

    result += "MISSING VALUES:\n"
    result += df.isnull().sum().to_string() + "\n\n"

    result += "NUMERICAL STATISTICS:\n"

    numeric_df = df.select_dtypes(include="number")

    if not numeric_df.empty:
        result += numeric_df.describe().round(2).to_string()
    else:
        result += "No numerical columns found."

    result += "\n\n"

    result += "UNIQUE VALUES:\n"

    for column in df.columns:

        result += column + ": "
        result += str(df[column].nunique()) + "\n"

    return result



def apply_conditions(df, conditions, logic):
    if logic.lower() not in ["and", "or"]:
        raise ValueError("Logic must be and or or")

    if conditions is None:
        return df
    if not conditions:
        raise ValueError("At least one condition is required")

    masks = []

    for column, operator, value in conditions:

        if column not in df.columns:
            raise ValueError("Column not found: " + column)

        if operator == "contains":

            mask = df[column].astype("string").str.contains(
                str(value),
                case=False,
                na=False,
                regex=False
            )

        elif operator in ["==", "!=", ">", ">=", "<", "<="]:

            series = df[column]

            if pd.api.types.is_numeric_dtype(series):
                value = float(value)
            elif operator in [">", ">=", "<", "<="]:
                try:
                    value = pd.to_datetime(value, format="ISO8601", utc=True, errors="raise")
                    series = pd.to_datetime(series, utc=True, errors="raise")
                except (TypeError, ValueError) as error:
                    raise ValueError("Range filters need numbers or a date column with an ISO date bound.") from error

            if operator == "==":
                mask = series == value
            elif operator == "!=":
                mask = series != value
            elif operator == ">":
                mask = series > value
            elif operator == ">=":
                mask = series >= value
            elif operator == "<":
                mask = series < value
            else:
                mask = series <= value

        else:
            raise ValueError("Unsupported operator")

        masks.append(mask)

    result = masks[0]

    for mask in masks[1:]:

        if logic.lower() == "and":
            result = result & mask
        else:
            result = result | mask

    return df[result]


def filter_csv(filename, conditions, logic="and", limit=10, offset=0):
    if not 1 <= limit <= 50 or offset < 0:
        raise ValueError("Use a limit of 1–50 and a nonnegative offset.")
    if not conditions:
        raise ValueError("At least one condition is required")
    return format_preview(apply_conditions(load_csv(filename), conditions, logic), limit, offset)


def sort_csv(filename, column, ascending=True):

    df = load_csv(filename)

    if column not in df.columns:
        raise ValueError("Column not found")

    result = df.sort_values(
        by=column,
        ascending=ascending
    )

    return format_preview(result)


def validate_aggregation(series, operation):
    if operation not in {"sum", "mean", "median", "min", "max", "count"}:
        raise ValueError("Unsupported operation")
    if operation != "count" and not pd.api.types.is_numeric_dtype(series):
        raise ValueError("Operation requires a numerical column")


def aggregate_csv(filename, column, operation, conditions=None, logic="and"):

    df = apply_conditions(load_csv(filename), conditions, logic)

    if column not in df.columns:
        raise ValueError("Column not found")

    validate_aggregation(df[column], operation)
    if df.empty and operation != "count":
        return "No matching rows."
    return str(df[column].agg(operation))



def group_csv(filename, group_column, value_column, operation, conditions=None, logic="and"):

    df = apply_conditions(load_csv(filename), conditions, logic)

    if group_column not in df.columns:
        raise ValueError("Group column not found")

    if value_column not in df.columns:
        raise ValueError("Value column not found")

    validate_aggregation(df[value_column], operation)
    if df.empty:
        return "No matching rows."

    grouped = df.groupby(group_column, dropna=False)[value_column]

    result = grouped.agg(operation)

    return result.to_string()


def correlation_csv(filename):

    df = load_csv(filename)

    numeric_df = df.select_dtypes(include="number")

    if numeric_df.shape[1] < 2:
        raise ValueError("At least two numerical columns are required")

    result = numeric_df.corr()

    return result.round(3).to_string()


def return_correlation_csv(filename, date_column, group_column, value_column, group_a, group_b):
    """Correlate percentage changes for two groups over matching intervals."""
    df = load_csv(filename)
    columns = [date_column, group_column, value_column]
    if len(set(columns)) != 3 or not set(columns).issubset(df.columns):
        raise ValueError("Choose three distinct existing date, group, and value columns.")

    groups = [group.strip().casefold() for group in (group_a, group_b)]
    if groups[0] == groups[1]:
        raise ValueError("Choose two different groups.")
    labels = df[group_column].astype("string").str.strip().str.casefold()
    returns = []
    for group in groups:
        dates = pd.to_datetime(df.loc[labels == group, date_column], errors="raise")
        values = pd.to_numeric(df.loc[labels == group, value_column], errors="raise")
        if dates.isna().any() or dates.duplicated().any():
            raise ValueError("Each selected group must have unique, nonmissing dates.")
        series = pd.Series(values.to_numpy(dtype=float, na_value=float("nan")), index=dates).sort_index()
        intervals = pd.DataFrame({
            "previous_date": series.index.to_series().shift(),
            "change": series.pct_change(fill_method=None),
        }).replace([float("inf"), float("-inf")], float("nan")).dropna()
        returns.append(intervals.set_index("previous_date", append=True)["change"])

    matched = pd.concat(returns, axis=1, join="inner")
    if len(matched) < 3 or (matched.nunique() < 2).any():
        raise ValueError("Need at least three matching returns and variation in both groups.")
    return {
        "groups": [group_a, group_b],
        "value_column": value_column,
        "pearson_return_correlation": float(matched.iloc[:, 0].corr(matched.iloc[:, 1])),
        "matched_returns": len(matched),
    }


