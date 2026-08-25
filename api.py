from io import BytesIO, StringIO
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ============================================================
# FastAPI Application
# ============================================================

app = FastAPI(
    title="Automated Data Analytics Dashboard API",
    description=(
        "REST API backend for uploading, analyzing, cleaning "
        "and exploring CSV datasets."
    ),
    version="1.0.0",
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# In-Memory Dataset Storage
# ============================================================

original_df: Optional[pd.DataFrame] = None
cleaned_df: Optional[pd.DataFrame] = None

uploaded_filename: Optional[str] = None


# ============================================================
# Pydantic Models
# ============================================================

class CleaningRequest(BaseModel):
    remove_duplicates: bool = False

    fill_missing_numeric: bool = False

    numeric_fill_method: str = Field(
        default="mean",
        pattern="^(mean|median)$",
    )

    fill_missing_categorical: bool = False

    drop_missing_rows: bool = False

    convert_column: Optional[str] = None

    convert_to_numeric: bool = False

    convert_to_string: bool = False

    convert_to_datetime: bool = False


# ============================================================
# Helper Functions
# ============================================================

def require_dataset() -> pd.DataFrame:
    """Return the uploaded dataset or raise an HTTP error."""

    if original_df is None:
        raise HTTPException(
            status_code=404,
            detail="No dataset has been uploaded yet.",
        )

    return original_df


def require_cleaned_dataset() -> pd.DataFrame:
    """Return cleaned dataset if available, otherwise original copy."""

    if cleaned_df is not None:
        return cleaned_df

    if original_df is not None:
        return original_df.copy()

    raise HTTPException(
        status_code=404,
        detail="No dataset is available.",
    )


def sanitize_value(value: Any) -> Any:
    """Convert NumPy/Pandas values into JSON-safe values."""

    if value is None:
        return None

    if pd.isna(value):
        return None

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, np.ndarray):
        return [
            sanitize_value(item)
            for item in value.tolist()
        ]

    return value


def dataframe_to_records(df: pd.DataFrame):
    """Convert DataFrame to JSON-safe records."""

    records = df.to_dict(orient="records")

    return [
        {
            str(key): sanitize_value(value)
            for key, value in record.items()
        }
        for record in records
    ]


def safe_column_name(column: Any) -> str:
    """Convert column name to string."""

    return str(column)


def get_numeric_columns(df: pd.DataFrame):
    return [
        safe_column_name(column)
        for column in df.select_dtypes(
            include=np.number
        ).columns
    ]


def get_categorical_columns(df: pd.DataFrame):
    return [
        safe_column_name(column)
        for column in df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns
    ]


def generate_insights(df: pd.DataFrame):
    """Generate automatic data insights."""

    insights = []

    rows, columns = df.shape

    insights.append(
        f"The dataset contains {rows:,} rows and {columns:,} columns."
    )

    numerical_columns = get_numeric_columns(df)
    categorical_columns = get_categorical_columns(df)

    if numerical_columns:
        insights.append(
            f"The dataset contains {len(numerical_columns)} "
            f"numerical column(s): "
            f"{', '.join(numerical_columns[:10])}."
        )

    if categorical_columns:
        insights.append(
            f"The dataset contains {len(categorical_columns)} "
            f"categorical column(s): "
            f"{', '.join(categorical_columns[:10])}."
        )

    missing_total = int(
        df.isna().sum().sum()
    )

    if missing_total > 0:
        missing_series = (
            df.isna()
            .sum()
            .sort_values(ascending=False)
        )

        top_missing_column = missing_series.index[0]
        top_missing_count = int(
            missing_series.iloc[0]
        )

        insights.append(
            f"The dataset contains {missing_total:,} "
            f"missing value(s). The column with the most "
            f"missing values is '{top_missing_column}' "
            f"with {top_missing_count:,} missing value(s)."
        )
    else:
        insights.append(
            "The dataset does not contain missing values."
        )

    duplicate_count = int(
        df.duplicated().sum()
    )

    if duplicate_count > 0:

        duplicate_percentage = (
            duplicate_count / len(df) * 100
            if len(df) > 0
            else 0
        )

        insights.append(
            f"The dataset contains {duplicate_count:,} "
            f"duplicate row(s), representing "
            f"{duplicate_percentage:.2f}% of the dataset."
        )

    else:
        insights.append(
            "The dataset does not contain duplicate rows."
        )

    if numerical_columns:

        numeric_means = (
            df[numerical_columns]
            .mean(numeric_only=True)
            .dropna()
        )

        if not numeric_means.empty:

            highest_mean_column = (
                numeric_means.idxmax()
            )

            insights.append(
                f"'{highest_mean_column}' has the highest "
                f"average value among numerical columns "
                f"({numeric_means.max():,.2f})."
            )

    if categorical_columns:

        for column in categorical_columns[:3]:

            if df[column].notna().any():

                mode = df[column].mode()

                if not mode.empty:

                    insights.append(
                        f"In '{column}', the most common "
                        f"value is '{mode.iloc[0]}'."
                    )

    return insights


# ============================================================
# Root Endpoint
# ============================================================

@app.get("/")
def root():
    return {
        "message": "Automated Data Analytics Dashboard API",
        "version": "1.0.0",
        "docs": "/docs",
        "status": "running",
    }


# ============================================================
# Health Endpoint
# ============================================================

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "dataset_uploaded": original_df is not None,
        "filename": uploaded_filename,
    }


# ============================================================
# Upload CSV
# ============================================================

@app.post("/upload")
async def upload_csv(
    file: UploadFile = File(...)
):
    global original_df
    global cleaned_df
    global uploaded_filename

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A file must be provided.",
        )

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported.",
        )

    try:

        file_content = await file.read()

        if not file_content:
            raise HTTPException(
                status_code=400,
                detail="The uploaded CSV file is empty.",
            )

        try:

            df = pd.read_csv(
                BytesIO(file_content)
            )

        except UnicodeDecodeError:

            df = pd.read_csv(
                BytesIO(file_content),
                encoding="latin-1",
            )

        except pd.errors.EmptyDataError:

            raise HTTPException(
                status_code=400,
                detail="The CSV file does not contain any data.",
            )

        except pd.errors.ParserError:

            raise HTTPException(
                status_code=400,
                detail=(
                    "Unable to parse the CSV file. "
                    "Please check its formatting."
                ),
            )

        if df.empty:

            raise HTTPException(
                status_code=400,
                detail="The uploaded dataset contains zero rows.",
            )

        if len(df.columns) == 0:

            raise HTTPException(
                status_code=400,
                detail="The dataset does not contain columns.",
            )

        # Convert column names to strings
        df.columns = [
            str(column)
            for column in df.columns
        ]

        original_df = df.copy(deep=True)

        cleaned_df = df.copy(deep=True)

        uploaded_filename = file.filename

        return {
            "message": "CSV uploaded successfully.",
            "filename": uploaded_filename,
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": list(df.columns),
        }

    except HTTPException:
        raise

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=f"Failed to process CSV file: {exc}",
        )


# ============================================================
# Overview
# ============================================================

@app.get("/overview")
def overview():

    df = require_dataset()

    numerical_columns = get_numeric_columns(df)

    categorical_columns = get_categorical_columns(df)

    missing_total = int(
        df.isna().sum().sum()
    )

    data_types = {
        safe_column_name(column): str(dtype)
        for column, dtype in df.dtypes.items()
    }

    return {
        "filename": uploaded_filename,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "numerical_columns_count": len(
            numerical_columns
        ),
        "categorical_columns_count": len(
            categorical_columns
        ),
        "missing_values_total": missing_total,
        "duplicate_rows": int(
            df.duplicated().sum()
        ),
        "data_types": data_types,
        "preview": dataframe_to_records(
            df.head(10)
        ),
    }


# ============================================================
# Statistical Summary
# ============================================================

@app.get("/summary")
def summary():

    df = require_dataset()

    numerical_columns = get_numeric_columns(df)

    categorical_columns = get_categorical_columns(df)

    numerical_summary = {}

    if numerical_columns:

        numeric_description = (
            df[numerical_columns]
            .describe()
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
        )

        numerical_summary = {
            column: {
                str(index): sanitize_value(value)
                for index, value in series.items()
            }
            for column, series
            in numeric_description.items()
        }

    categorical_summary = {}

    for column in categorical_columns:

        series = df[column]

        non_null = series.dropna()

        top_value = None
        top_frequency = None

        if not non_null.empty:

            mode = non_null.mode()

            if not mode.empty:

                top_value = sanitize_value(
                    mode.iloc[0]
                )

                top_frequency = int(
                    non_null.value_counts().iloc[0]
                )

        categorical_summary[column] = {
            "count": int(non_null.shape[0]),
            "unique": int(non_null.nunique()),
            "top": top_value,
            "freq": top_frequency,
        }

    return {
        "numerical_summary": numerical_summary,
        "categorical_summary": categorical_summary,
    }


# ============================================================
# Missing Values
# ============================================================

@app.get("/missing-values")
def missing_values():

    df = require_dataset()

    total_rows = len(df)

    result = []

    for column in df.columns:

        missing_count = int(
            df[column].isna().sum()
        )

        percentage = (
            missing_count / total_rows * 100
            if total_rows > 0
            else 0
        )

        result.append(
            {
                "column": safe_column_name(column),
                "missing_count": missing_count,
                "missing_percentage": round(
                    percentage,
                    2,
                ),
                "non_missing_count": int(
                    total_rows - missing_count
                ),
            }
        )

    result.sort(
        key=lambda item: item["missing_count"],
        reverse=True,
    )

    return {
        "total_missing_values": int(
            df.isna().sum().sum()
        ),
        "columns": result,
    }


# ============================================================
# Duplicate Analysis
# ============================================================

@app.get("/duplicates")
def duplicates():

    df = require_dataset()

    duplicate_count = int(
        df.duplicated().sum()
    )

    percentage = (
        duplicate_count / len(df) * 100
        if len(df) > 0
        else 0
    )

    return {
        "duplicate_rows": duplicate_count,
        "duplicate_percentage": round(
            percentage,
            2,
        ),
        "total_rows": int(len(df)),
    }


# ============================================================
# Correlation
# ============================================================

@app.get("/correlation")
def correlation():

    df = require_dataset()

    numerical_columns = get_numeric_columns(df)

    if len(numerical_columns) < 2:

        return {
            "message": (
                "At least two numerical columns "
                "are required for correlation analysis."
            ),
            "correlation_matrix": {},
        }

    correlation_df = (
        df[numerical_columns]
        .corr()
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
    )

    correlation_dict = {}

    for column, values in correlation_df.items():

        correlation_dict[column] = {
            str(index): sanitize_value(value)
            for index, value in values.items()
        }

    return {
        "columns": numerical_columns,
        "correlation_matrix": correlation_dict,
    }


# ============================================================
# Automatic Insights
# ============================================================

@app.get("/insights")
def insights():

    df = require_dataset()

    return {
        "insights": generate_insights(df)
    }


# ============================================================
# Categorical Analysis
# ============================================================

@app.get("/categorical-analysis")
def categorical_analysis(
    column: str = Query(
        ...,
        min_length=1,
    )
):

    df = require_dataset()

    if column not in df.columns:

        raise HTTPException(
            status_code=404,
            detail=f"Column '{column}' does not exist.",
        )

    if column not in get_categorical_columns(df):

        raise HTTPException(
            status_code=400,
            detail=(
                f"Column '{column}' is not categorical."
            ),
        )

    value_counts = (
        df[column]
        .fillna("Missing")
        .astype(str)
        .value_counts()
        .head(50)
    )

    result = [
        {
            "value": str(value),
            "count": int(count),
        }
        for value, count
        in value_counts.items()
    ]

    return {
        "column": column,
        "unique_values": int(
            df[column].nunique(dropna=True)
        ),
        "value_counts": result,
    }


# ============================================================
# Outlier Analysis
# ============================================================

@app.get("/outliers")
def outliers():

    df = require_dataset()

    numerical_columns = get_numeric_columns(df)

    result = []

    for column in numerical_columns:

        series = pd.to_numeric(
            df[column],
            errors="coerce",
        ).dropna()

        if series.empty:

            result.append(
                {
                    "column": column,
                    "outlier_count": 0,
                    "lower_bound": None,
                    "upper_bound": None,
                }
            )

            continue

        q1 = series.quantile(0.25)

        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - (1.5 * iqr)

        upper_bound = q3 + (1.5 * iqr)

        outlier_count = int(
            (
                (series < lower_bound)
                | (series > upper_bound)
            ).sum()
        )

        result.append(
            {
                "column": column,
                "outlier_count": outlier_count,
                "outlier_percentage": round(
                    outlier_count / len(series) * 100,
                    2,
                ),
                "lower_bound": round(
                    float(lower_bound),
                    4,
                ),
                "upper_bound": round(
                    float(upper_bound),
                    4,
                ),
            }
        )

    return {
        "columns": result
    }


# ============================================================
# Visualization Data
# ============================================================

@app.get("/visualization-data")
def visualization_data():

    df = require_dataset()

    numerical_columns = get_numeric_columns(df)

    categorical_columns = get_categorical_columns(df)

    numeric_data = {}

    for column in numerical_columns:

        numeric_series = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        numeric_data[column] = [
            sanitize_value(value)
            for value in numeric_series.tolist()
        ]

    categorical_data = {}

    for column in categorical_columns:

        counts = (
            df[column]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .head(50)
        )

        categorical_data[column] = {
            str(key): int(value)
            for key, value in counts.items()
        }

    return {
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "numeric_data": numeric_data,
        "categorical_data": categorical_data,
    }


# ============================================================
# Clean Dataset
# ============================================================

@app.post("/clean")
def clean_dataset(
    request: CleaningRequest
):

    global cleaned_df

    df = require_dataset()

    working_df = df.copy(deep=True)

    rows_before = len(working_df)

    operations_performed = []

    # --------------------------------------------------------
    # Remove duplicates
    # --------------------------------------------------------

    if request.remove_duplicates:

        before = len(working_df)

        working_df = working_df.drop_duplicates()

        removed = before - len(working_df)

        operations_performed.append(
            f"Removed {removed} duplicate row(s)."
        )

    # --------------------------------------------------------
    # Fill numerical missing values
    # --------------------------------------------------------

    if request.fill_missing_numeric:

        numerical_columns = get_numeric_columns(
            working_df
        )

        for column in numerical_columns:

            numeric_series = pd.to_numeric(
                working_df[column],
                errors="coerce",
            )

            if request.numeric_fill_method == "mean":

                fill_value = numeric_series.mean()

            else:

                fill_value = numeric_series.median()

            if pd.notna(fill_value):

                working_df[column] = (
                    numeric_series.fillna(
                        fill_value
                    )
                )

        operations_performed.append(
            "Filled missing numerical values using "
            f"{request.numeric_fill_method}."
        )

    # --------------------------------------------------------
    # Fill categorical missing values
    # --------------------------------------------------------

    if request.fill_missing_categorical:

        categorical_columns = get_categorical_columns(
            working_df
        )

        for column in categorical_columns:

            mode = (
                working_df[column]
                .dropna()
                .mode()
            )

            if not mode.empty:

                working_df[column] = (
                    working_df[column]
                    .fillna(mode.iloc[0])
                )

        operations_performed.append(
            "Filled missing categorical values using mode."
        )

    # --------------------------------------------------------
    # Drop missing rows
    # --------------------------------------------------------

    if request.drop_missing_rows:

        before = len(working_df)

        working_df = working_df.dropna()

        removed = before - len(working_df)

        operations_performed.append(
            f"Dropped {removed} row(s) containing missing values."
        )

    # --------------------------------------------------------
    # Data type conversion
    # --------------------------------------------------------

    conversion_flags = [
        request.convert_to_numeric,
        request.convert_to_string,
        request.convert_to_datetime,
    ]

    conversion_count = sum(
        bool(flag)
        for flag in conversion_flags
    )

    if conversion_count > 1:

        raise HTTPException(
            status_code=400,
            detail=(
                "Only one data-type conversion operation "
                "can be selected at a time."
            ),
        )

    if conversion_count == 1:

        if not request.convert_column:

            raise HTTPException(
                status_code=400,
                detail=(
                    "A column must be selected "
                    "for data-type conversion."
                ),
            )

        if request.convert_column not in working_df.columns:

            raise HTTPException(
                status_code=404,
                detail=(
                    f"Column '{request.convert_column}' "
                    "does not exist."
                ),
            )

        column = request.convert_column

        try:

            if request.convert_to_numeric:

                working_df[column] = pd.to_numeric(
                    working_df[column],
                    errors="coerce",
                )

                operations_performed.append(
                    f"Converted '{column}' to numeric."
                )

            elif request.convert_to_string:

                working_df[column] = (
                    working_df[column]
                    .astype("string")
                )

                operations_performed.append(
                    f"Converted '{column}' to string."
                )

            elif request.convert_to_datetime:

                working_df[column] = pd.to_datetime(
                    working_df[column],
                    errors="coerce",
                )

                operations_performed.append(
                    f"Converted '{column}' to datetime."
                )

        except Exception as exc:

            raise HTTPException(
                status_code=400,
                detail=(
                    f"Could not convert column "
                    f"'{column}': {exc}"
                ),
            )

    # --------------------------------------------------------
    # Store cleaned copy
    # --------------------------------------------------------

    cleaned_df = working_df.copy(deep=True)

    rows_after = len(cleaned_df)

    return {
        "message": "Dataset cleaned successfully.",
        "rows_before": int(rows_before),
        "rows_after": int(rows_after),
        "columns_after": int(
            cleaned_df.shape[1]
        ),
        "missing_values_after": int(
            cleaned_df.isna().sum().sum()
        ),
        "duplicate_rows_after": int(
            cleaned_df.duplicated().sum()
        ),
        "operations_performed": operations_performed,
        "preview": dataframe_to_records(
            cleaned_df.head(10)
        ),
    }


# ============================================================
# Download Cleaned Dataset
# ============================================================

@app.get("/download-cleaned")
def download_cleaned():

    df = require_cleaned_dataset()

    csv_buffer = StringIO()

    df.to_csv(
        csv_buffer,
        index=False,
    )

    return {
        "filename": "cleaned_dataset.csv",
        "csv": csv_buffer.getvalue(),
    }