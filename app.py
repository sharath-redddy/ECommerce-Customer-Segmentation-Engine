from datetime import datetime
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "outputs" / "csv" / "segment_output.csv"

st.set_page_config(
    page_title="E-Commerce Product & Review Intelligence Engine",
    page_icon="📊",
    layout="wide",
)

st.title("📊 E-Commerce Product Listing & Sentiment Intelligence Hub")
st.markdown("---")

# --- SIDEBAR: DATA FRESHNESS & PIPELINE CONTROLS ---
st.sidebar.header("⚙️ Data & Pipeline Controls")
uploaded_file = st.sidebar.file_uploader("Upload Custom Segmented CSV", type=["csv"])

if st.sidebar.button("🔄 Rebuild Pipeline From Source"):
    with st.spinner("Running end-to-end segmentation pipeline..."):
        sys.path.insert(0, str(PROJECT_ROOT / "src"))
        from pipeline import run_master_pipeline
        run_master_pipeline()
    st.sidebar.success("Pipeline completed! Reloading data...")
    st.rerun()

df = None
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
        st.error(f"Cannot read CSV: {exc}")
        st.stop()
    st.sidebar.info(f"Loaded uploaded file: **{uploaded_file.name}** ({len(df):,} rows)")
elif DATA_PATH.exists():
    df = pd.read_csv(DATA_PATH)
    last_modified = datetime.fromtimestamp(DATA_PATH.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    st.sidebar.success(f"**Data Freshness:** Last updated `{last_modified}` ({len(df):,} listings)")

if df is not None:
    required = {"Listing_ID", "Aggregated_Listing_Value", "Source_Record_Count", "Average_Sentiment", "Strategic_Segment", "Sentiment_Label"}
    missing = required - set(df.columns)
    if missing:
        st.error(f"Invalid CSV: missing {sorted(missing)}")
        st.stop()
    for c in ["Aggregated_Listing_Value", "Source_Record_Count", "Average_Sentiment"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if df[c].isna().any() or not __import__('numpy').isfinite(df[c]).all():
            st.error(f"Invalid numeric values in {c}")
            st.stop()
    if df["Listing_ID"].isna().any() or df["Listing_ID"].duplicated().any():
        st.error("Listing IDs must be present and unique.")
        st.stop()
    st.caption("Listing prices are not revenue. Sentiment is estimated from source review fields; individual reviews are not verified.")

if df is not None and not df.empty:
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Listings Evaluated", f"{df['Listing_ID'].nunique():,}")
    with col2:
        st.metric("Sum of Listing Prices", f"£{df['Aggregated_Listing_Value'].sum():,.2f}")
    with col3:
        st.metric("Avg Source Records per Listing", f"{df['Source_Record_Count'].mean():.1f}")
    with col4:
        st.metric("Average Sentiment Score", f"{df['Average_Sentiment'].mean():+.2f}")

    st.markdown("---")

    left_chart, right_chart = st.columns(2)
    with left_chart:
        st.subheader("📈 Segment Listing Value Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(
    data=df,
    x="Strategic_Segment",
    y="Aggregated_Listing_Value",
    hue="Strategic_Segment",
    estimator="mean",
    errorbar=None,
    palette="Set2",
    legend=False,
    ax=ax,
)
        plt.xticks(rotation=15)
        plt.ylabel("Average Listing Value (£)")
        st.pyplot(fig)

    with right_chart:
        st.subheader("Average Listing Value by Segment")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(
    data=df,
    x="Sentiment_Label",
    y="Average_Sentiment",
    hue="Sentiment_Label",
    palette="Pastel1",
    legend=False,
    ax=ax
)
        st.pyplot(fig)

    st.markdown("---")

    st.subheader("🔍 Production Segment Data Explorer")
    selected_segment = st.selectbox(
        "Filter Registry by Strategic Segment:",
        df["Strategic_Segment"].unique(),
    )
    filtered_df = df[df["Strategic_Segment"] == selected_segment]

    display_cols = [
        c
        for c in [
            "Listing_ID",
            "Review_Recency_Days",
            "Source_Record_Count",
            "Average_Listing_Price",
            "Aggregated_Listing_Value",
            "Average_Sentiment",
            "Sentiment_Label",
        ]
        if c in filtered_df.columns
    ]
    st.dataframe(filtered_df[display_cols], width="stretch")
else:
    st.warning(
        "⚠️ No active dataset found. Click **Rebuild Pipeline From Source** in the sidebar "
        "or run `python src/pipeline.py` to generate the analytical outputs."
    )
