# fastapi


# 📊 Automated Data Analytics Dashboard

A professional Data Analytics Dashboard built with **Streamlit + FastAPI** that allows users to upload any CSV dataset and automatically explore, analyze, visualize, clean, and download their data.

The project separates the user interface from the data-processing backend:

```text
User
  ↓
Streamlit UI
  ↓
CSV Upload
  ↓
FastAPI REST API
  ↓
Pandas / NumPy
  ↓
Data Analysis
  ↓
JSON Response
  ↓
Streamlit Visualization