import io
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st


# ============================================================
# Configuration
# ============================================================

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="Automated Data Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# Helper Functions
# ============================================================

def api_request(method, endpoint, **kwargs):
    """Send a request to FastAPI and return the JSON response."""
    try:
        response = requests.request(
            method,
            f"{API_URL}{endpoint}",
            timeout=60,
            **kwargs,
        )

        if response.status_code >= 400:
            try:
                error_detail = response.json().get("detail", response.text)
            except ValueError:
                error_detail = response.text

            st.error(
                f"FastAPI returned an error ({response.status_code}): "
                f"{error_detail}"
            )
            return None

        return response.json()

    except requests.exceptions.ConnectionError:
        st.error(
            "❌ Cannot connect to the FastAPI backend.\n\n"
            "Please make sure FastAPI is running with:\n\n"
            "`uvicorn api:app --reload`"
        )
        return None

    except requests.exceptions.Timeout:
        st.error("⏱️ The FastAPI request timed out. Please try again.")
        return None

    except requests.exceptions.RequestException as exc:
        st.error(f"❌ API request failed: {exc}")
        return None


def format_number(value):
    """Format dashboard numbers safely."""
    if value is None:
        return "N/A"

    if isinstance(value, float):
        return f"{value:,.2f}"

    return f"{value:,}"


def display_insight_card(title, value, description):
    """Display a small insight card."""
    st.markdown(
        f"""
        <div style="
            padding: 18px;
            border-radius: 12px;
            border: 1px solid #ddd;
            background-color: #f8f9fa;
            margin-bottom: 10px;
        ">
            <h4 style="margin: 0;">{title}</h4>
            <h2 style="margin: 8px 0;">{value}</h2>
            <p style="margin: 0; color: #666;">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# Header
# ============================================================

st.title("📊 Automated Data Analytics Dashboard")
st.caption(
    "Upload any CSV dataset and automatically explore, analyze, "
    "visualize and clean your data using Streamlit + FastAPI."
)

# Backend status
health = api_request("GET", "/health")

if health:
    st.success("🟢 FastAPI backend connected")
else:
    st.warning(
        "FastAPI backend is not available. Start it using "
        "`uvicorn api:app --reload`."
    )


# ============================================================
# File Upload
# ============================================================

st.header("📁 Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload a CSV file",
    type=["csv"],
    help="Upload any CSV dataset. The application does not require fixed column names.",
)

if uploaded_file is None:
    st.info("👆 Upload a CSV file to start the analysis.")
    st.stop()


# ============================================================
# Upload to FastAPI
# ============================================================

if (
    "uploaded_filename" not in st.session_state
    or st.session_state.uploaded_filename != uploaded_file.name
):

    with st.spinner("Uploading dataset to FastAPI..."):
        try:
            file_bytes = uploaded_file.getvalue()

            response = api_request(
                "POST",
                "/upload",
                files={
                    "file": (
                        uploaded_file.name,
                        file_bytes,
                        "text/csv",
                    )
                },
            )

            if response:
                st.session_state.uploaded_filename = uploaded_file.name
                st.session_state.upload_response = response
                st.session_state.clean_response = None
                st.success(response.get("message", "Dataset uploaded successfully."))

        except Exception as exc:
            st.error(f"Upload failed: {exc}")
            st.stop()


# ============================================================
# Dataset Overview
# ============================================================

overview = api_request("GET", "/overview")

if not overview:
    st.stop()

st.header("📌 Dataset Overview")

col1, col2, col3, col4, col5, col6 = st.columns(6)

with col1:
    display_insight_card(
        "Rows",
        format_number(overview.get("rows")),
        "Total records",
    )

with col2:
    display_insight_card(
        "Columns",
        format_number(overview.get("columns")),
        "Total features",
    )

with col3:
    display_insight_card(
        "Numerical",
        format_number(overview.get("numerical_columns_count")),
        "Numerical columns",
    )

with col4:
    display_insight_card(
        "Categorical",
        format_number(overview.get("categorical_columns_count")),
        "Categorical columns",
    )

with col5:
    display_insight_card(
        "Missing",
        format_number(overview.get("missing_values_total")),
        "Missing cells",
    )

with col6:
    display_insight_card(
        "Duplicates",
        format_number(overview.get("duplicate_rows")),
        "Duplicate rows",
    )


# ============================================================
# Sidebar
# ============================================================

st.sidebar.title("⚙️ Dashboard Controls")

st.sidebar.write(
    "Use the controls below to clean your dataset. "
    "Cleaning operations are performed on a backend copy."
)


# ============================================================
# Dataset Preview
# ============================================================

st.header("👀 Dataset Preview")

preview = overview.get("preview", [])

if preview:
    preview_df = pd.DataFrame(preview)
    st.dataframe(
        preview_df,
        use_container_width=True,
        height=300,
    )
else:
    st.info("No preview data available.")


# ============================================================
# Data Types
# ============================================================

st.header("🔤 Data Types")

dtypes = overview.get("data_types", {})

dtype_df = pd.DataFrame(
    {
        "Column": list(dtypes.keys()),
        "Data Type": list(dtypes.values()),
    }
)

if not dtype_df.empty:
    st.dataframe(dtype_df, use_container_width=True)


# ============================================================
# Missing Value Analysis
# ============================================================

st.header("❓ Missing-Value Analysis")

missing_data = api_request("GET", "/missing-values")

if missing_data:

    missing_df = pd.DataFrame(
        missing_data.get("columns", [])
    )

    if not missing_df.empty:
        st.dataframe(
            missing_df,
            use_container_width=True,
        )

        chart_df = missing_df[
            missing_df["missing_count"] > 0
        ]

        if not chart_df.empty:
            fig = px.bar(
                chart_df,
                x="column",
                y="missing_count",
                title="Missing Values by Column",
                text="missing_count",
            )

            fig.update_layout(
                xaxis_title="Column",
                yaxis_title="Missing Values",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )
        else:
            st.success("✅ No missing values found.")


# ============================================================
# Duplicate Analysis
# ============================================================

st.header("🔁 Duplicate Analysis")

duplicates = api_request("GET", "/duplicates")

if duplicates:

    d1, d2 = st.columns(2)

    with d1:
        st.metric(
            "Duplicate Rows",
            duplicates.get("duplicate_rows", 0),
        )

    with d2:
        st.metric(
            "Duplicate Percentage",
            f"{duplicates.get('duplicate_percentage', 0):.2f}%",
        )

    if duplicates.get("duplicate_rows", 0) == 0:
        st.success("✅ No duplicate rows found.")
    else:
        st.warning(
            f"⚠️ {duplicates.get('duplicate_rows')} duplicate rows found."
        )


# ============================================================
# Statistical Summary
# ============================================================

st.header("📈 Statistical Summary")

summary = api_request("GET", "/summary")

if summary:

    numeric_summary = pd.DataFrame(
        summary.get("numerical_summary", {})
    ).T

    if not numeric_summary.empty:
        st.subheader("Numerical Statistics")
        st.dataframe(
            numeric_summary,
            use_container_width=True,
        )

    categorical_summary = summary.get(
        "categorical_summary",
        {},
    )

    if categorical_summary:
        st.subheader("Categorical Statistics")

        cat_rows = []

        for column, values in categorical_summary.items():
            cat_rows.append(
                {
                    "Column": column,
                    "Unique Values": values.get("unique"),
                    "Top Value": values.get("top"),
                    "Top Frequency": values.get("freq"),
                }
            )

        cat_df = pd.DataFrame(cat_rows)

        if not cat_df.empty:
            st.dataframe(
                cat_df,
                use_container_width=True,
            )


# ============================================================
# Numerical Analysis
# ============================================================

st.header("🔢 Numerical Analysis")

numerical_columns = overview.get(
    "numerical_columns",
    [],
)

if numerical_columns:

    selected_numeric = st.selectbox(
        "Select a numerical column",
        numerical_columns,
        key="numeric_analysis",
    )

    numeric_summary = summary.get(
        "numerical_summary",
        {},
    )

    selected_stats = numeric_summary.get(
        selected_numeric,
        {},
    )

    if selected_stats:
        m1, m2, m3, m4 = st.columns(4)

        with m1:
            st.metric(
                "Mean",
                f"{selected_stats.get('mean', 0):,.2f}",
            )

        with m2:
            st.metric(
                "Median",
                f"{selected_stats.get('50%', 0):,.2f}",
            )

        with m3:
            st.metric(
                "Minimum",
                f"{selected_stats.get('min', 0):,.2f}",
            )

        with m4:
            st.metric(
                "Maximum",
                f"{selected_stats.get('max', 0):,.2f}",
            )


# ============================================================
# Categorical Analysis
# ============================================================

st.header("🏷️ Categorical Analysis")

categorical_columns = overview.get(
    "categorical_columns",
    [],
)

if categorical_columns:

    selected_category = st.selectbox(
        "Select a categorical column",
        categorical_columns,
        key="categorical_analysis",
    )

    categorical_data = api_request(
        "GET",
        "/categorical-analysis",
        params={
            "column": selected_category,
        },
    )

    if categorical_data:

        category_df = pd.DataFrame(
            categorical_data.get("value_counts", [])
        )

        if not category_df.empty:

            st.dataframe(
                category_df,
                use_container_width=True,
            )

            fig = px.bar(
                category_df.head(20),
                x="value",
                y="count",
                title=f"Top Values in {selected_category}",
                text="count",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )


# ============================================================
# Correlation Analysis
# ============================================================

st.header("🔗 Correlation Analysis")

correlation = api_request("GET", "/correlation")

if correlation:

    correlation_matrix = correlation.get(
        "correlation_matrix",
        {},
    )

    if correlation_matrix:

        correlation_df = pd.DataFrame(
            correlation_matrix
        )

        if not correlation_df.empty:

            fig = px.imshow(
                correlation_df,
                text_auto=".2f",
                aspect="auto",
                title="Correlation Heatmap",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            st.subheader("Correlation Matrix")

            st.dataframe(
                correlation_df,
                use_container_width=True,
            )

    else:
        st.info(
            "Correlation analysis requires at least two numerical columns."
        )


# ============================================================
# Outlier Analysis
# ============================================================

st.header("🚨 Outlier Analysis")

outliers = api_request("GET", "/outliers")

if outliers:

    outlier_rows = outliers.get("columns", [])

    if outlier_rows:

        outlier_df = pd.DataFrame(outlier_rows)

        st.dataframe(
            outlier_df,
            use_container_width=True,
        )

        if not outlier_df.empty:

            fig = px.bar(
                outlier_df,
                x="column",
                y="outlier_count",
                title="Outliers by Numerical Column",
                text="outlier_count",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )
    else:
        st.info("No numerical columns available for outlier analysis.")


# ============================================================
# Interactive Visualizations
# ============================================================

st.header("📊 Interactive Visualizations")

visualization_data = api_request(
    "GET",
    "/visualization-data",
)

if visualization_data:

    numeric_cols = visualization_data.get(
        "numerical_columns",
        [],
    )

    categorical_cols = visualization_data.get(
        "categorical_columns",
        [],
    )

    viz_type = st.selectbox(
        "Select visualization",
        [
            "Histogram",
            "Box Plot",
            "Scatter Plot",
            "Bar Chart",
        ],
    )

    if viz_type == "Histogram" and numeric_cols:

        column = st.selectbox(
            "Select column",
            numeric_cols,
            key="histogram_column",
        )

        values = visualization_data.get(
            "numeric_data",
            {},
        ).get(column, [])

        chart_df = pd.DataFrame(
            {
                column: values
            }
        )

        fig = px.histogram(
            chart_df,
            x=column,
            title=f"Distribution of {column}",
            marginal="box",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    elif viz_type == "Box Plot" and numeric_cols:

        column = st.selectbox(
            "Select column",
            numeric_cols,
            key="box_column",
        )

        values = visualization_data.get(
            "numeric_data",
            {},
        ).get(column, [])

        chart_df = pd.DataFrame(
            {
                column: values
            }
        )

        fig = px.box(
            chart_df,
            y=column,
            title=f"Box Plot of {column}",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    elif viz_type == "Scatter Plot" and len(numeric_cols) >= 2:

        x_column = st.selectbox(
            "X-axis",
            numeric_cols,
            key="scatter_x",
        )

        y_options = [
            column
            for column in numeric_cols
            if column != x_column
        ]

        if y_options:

            y_column = st.selectbox(
                "Y-axis",
                y_options,
                key="scatter_y",
            )

            x_values = visualization_data.get(
                "numeric_data",
                {},
            ).get(x_column, [])

            y_values = visualization_data.get(
                "numeric_data",
                {},
            ).get(y_column, [])

            scatter_df = pd.DataFrame(
                {
                    x_column: x_values,
                    y_column: y_values,
                }
            ).dropna()

            fig = px.scatter(
                scatter_df,
                x=x_column,
                y=y_column,
                title=f"{x_column} vs {y_column}",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

    elif viz_type == "Bar Chart" and categorical_cols:

        column = st.selectbox(
            "Select categorical column",
            categorical_cols,
            key="bar_column",
        )

        category_values = visualization_data.get(
            "categorical_data",
            {},
        ).get(column, {})

        chart_df = pd.DataFrame(
            {
                "Category": list(category_values.keys()),
                "Count": list(category_values.values()),
            }
        ).sort_values(
            "Count",
            ascending=False,
        ).head(20)

        fig = px.bar(
            chart_df,
            x="Category",
            y="Count",
            title=f"Top Categories in {column}",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    elif viz_type == "Histogram" and not numeric_cols:
        st.warning("No numerical columns are available.")

    elif viz_type == "Box Plot" and not numeric_cols:
        st.warning("No numerical columns are available.")

    elif viz_type == "Scatter Plot" and len(numeric_cols) < 2:
        st.warning(
            "Scatter plots require at least two numerical columns."
        )

    elif viz_type == "Bar Chart" and not categorical_cols:
        st.warning("No categorical columns are available.")


# ============================================================
# Automatically Generated Insights
# ============================================================

st.header("💡 Automatically Generated Key Insights")

insights = api_request("GET", "/insights")

if insights:

    insight_list = insights.get(
        "insights",
        [],
    )

    if insight_list:

        for index, insight in enumerate(
            insight_list,
            start=1,
        ):
            st.info(
                f"**Insight {index}:** {insight}"
            )

    else:
        st.info("No automatic insights could be generated.")


# ============================================================
# Data Cleaning
# ============================================================

st.header("🧹 Data Cleaning")

st.write(
    "Cleaning operations are applied to a copy of the dataset "
    "stored by FastAPI. The original uploaded file is never modified."
)

with st.expander("Open Data Cleaning Controls"):

    remove_duplicates = st.checkbox(
        "Remove duplicate rows",
    )

    fill_numeric = st.checkbox(
        "Fill missing numerical values",
    )

    numeric_method = "mean"

    if fill_numeric:
        numeric_method = st.radio(
            "Numerical missing-value method",
            ["mean", "median"],
            horizontal=True,
        )

    fill_categorical = st.checkbox(
        "Fill missing categorical values using Mode",
    )

    drop_missing = st.checkbox(
        "Drop rows containing missing values",
    )

    st.subheader("Convert Data Types")

    conversion_options = [
        "No conversion",
        "Convert selected column to numeric",
        "Convert selected column to string",
        "Convert selected column to datetime",
    ]

    conversion_type = st.selectbox(
        "Conversion operation",
        conversion_options,
    )

    conversion_column = None

    if conversion_type != "No conversion":

        all_columns = (
            overview.get("numerical_columns", [])
            + overview.get("categorical_columns", [])
        )

        conversion_column = st.selectbox(
            "Select column",
            all_columns,
        )

    clean_button = st.button(
        "🧹 Apply Cleaning Operations",
        type="primary",
    )

    if clean_button:

        operations = {
            "remove_duplicates": remove_duplicates,
            "fill_missing_numeric": fill_numeric,
            "numeric_fill_method": numeric_method,
            "fill_missing_categorical": fill_categorical,
            "drop_missing_rows": drop_missing,
            "convert_column": conversion_column,
            "convert_to_numeric": (
                conversion_type
                == "Convert selected column to numeric"
            ),
            "convert_to_string": (
                conversion_type
                == "Convert selected column to string"
            ),
            "convert_to_datetime": (
                conversion_type
                == "Convert selected column to datetime"
            ),
        }

        with st.spinner("Cleaning dataset..."):

            clean_result = api_request(
                "POST",
                "/clean",
                json=operations,
            )

        if clean_result:

            st.session_state.clean_response = clean_result

            st.success(
                clean_result.get(
                    "message",
                    "Cleaning completed successfully.",
                )
            )

            st.info(
                f"Rows before cleaning: "
                f"{clean_result.get('rows_before'):,}"
            )

            st.info(
                f"Rows after cleaning: "
                f"{clean_result.get('rows_after'):,}"
            )


# ============================================================
# Download Cleaned Dataset
# ============================================================

st.header("⬇️ Download Cleaned Dataset")

cleaned_data = api_request(
    "GET",
    "/download-cleaned",
)

if cleaned_data:

    csv_text = cleaned_data.get(
        "csv",
        "",
    )

    if csv_text:

        st.download_button(
            label="📥 Download Cleaned CSV",
            data=csv_text.encode("utf-8"),
            file_name="cleaned_dataset.csv",
            mime="text/csv",
        )

    else:
        st.info(
            "No cleaned dataset is currently available."
        )
else:
    st.info(
        "Apply a cleaning operation to generate a cleaned dataset."
    )


# ============================================================
# Footer
# ============================================================

st.markdown("---")

st.caption(
    "📊 Automated Data Analytics Dashboard | "
    "Streamlit + FastAPI + Pandas + NumPy + Plotly"
)