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
    df = pd.read_csv(uploaded_file)
    st.sidebar.info(f"Loaded uploaded file: **{uploaded_file.name}** ({len(df):,} rows)")
elif DATA_PATH.exists():
    df = pd.read_csv(DATA_PATH)
    last_modified = datetime.fromtimestamp(DATA_PATH.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    st.sidebar.success(f"**Data Freshness:** Last updated `{last_modified}` ({len(df):,} listings)")

if df is not None and not df.empty:
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Listings Evaluated", f"{df['Listing_ID'].nunique():,}")
    with col2:
        st.metric("Aggregated Listing Value", f"£{df['Aggregated_Listing_Value'].sum():,.2f}")
    with col3:
        st.metric("Avg Reviews per Listing", f"{df['Review_Count'].mean():.1f}")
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
            estimator=sum,
            errorbar=None,
            palette="Set2",
            ax=ax,
        )
        plt.xticks(rotation=15)
        plt.ylabel("Aggregated Listing Value (£)")
        st.pyplot(fig)

    with right_chart:
        st.subheader("🎯 Sentiment Distribution Profile Space")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df, x="Sentiment_Label", y="Average_Sentiment", palette="Pastel1", ax=ax)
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
            "Review_Count",
            "Average_Listing_Price",
            "Aggregated_Listing_Value",
            "Average_Sentiment",
            "Sentiment_Label",
        ]
        if c in filtered_df.columns
    ]
    st.dataframe(filtered_df[display_cols], use_container_width=True)
else:
    st.warning(
        "⚠️ No active dataset found. Click **Rebuild Pipeline From Source** in the sidebar "
        "or run `python src/pipeline.py` to generate the analytical outputs."
    )
