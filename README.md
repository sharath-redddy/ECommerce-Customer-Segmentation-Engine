# E-Commerce Product Listing & Review Intelligence Engine
## Behavioral Segmentation | Catalog Value Analytics, NLP Sentiment & Tableau

---

## Project Overview

This project is an end-to-end e-commerce product intelligence solution designed to transform raw marketplace product catalog and review records into actionable behavioral segments.

The pipeline validates and cleans public e-commerce records, engineers listing-level value and review-activity features, evaluates document-level sentiment polarity from customer reviews, selects an optimal number of K-Means clusters via silhouette analysis, and translates technical clusters into business-ready product listing cohorts.

The final outputs support two decision-making layers:

- **Tableau executive dashboard** for segment distribution, catalog value contribution, sentiment patterns, and listing-level exploration.
- **Streamlit analytics app** for interactive KPI monitoring, data freshness tracking, on-demand pipeline rebuilds, and segment-level data exploration.

The project is built with a modular, configuration-driven Python architecture so the workflow can either analyze marketplace product catalogs or be extended to customer-level transaction logs when `customer_id` and `order_id` fields are available.

---

## Business Problem

E-commerce merchandising and marketplace teams collect large volumes of product pricing and review feedback, but often struggle to answer:

- Which product listing segments represent the highest catalog value?
- Which listing groups exhibit lower sentiment or review engagement and need merchandising intervention?
- How should promotional, inventory, and quality-review efforts be prioritized across catalog tiers?
- How can listing price/value metrics and review sentiment be analyzed together rather than in isolation?

This project addresses those questions by combining listing-level behavioral metrics with document-level NLP sentiment scoring and unsupervised machine learning.

---

## Project Objectives

1. Build a schema-validated, path-portable e-commerce data-preprocessing workflow.
2. Engineer listing-level activity and value features (`Review_Recency_Days`, `Review_Count`, `Average_Listing_Price`, `Aggregated_Listing_Value`, `Average_Rating`) from marketplace records.
3. Score individual review texts via NLP sentiment analysis before aggregating per listing.
4. Identify natural behavioral clusters using K-Means with automated zero-variance feature guards and silhouette selection.
5. Convert technical cluster centroids into transparent, data-justified strategic segments.
6. Deliver portable dashboard (`.twbx`) and interactive Streamlit layers for merchandising and catalog decisions.

---

## Tech Stack

| Layer | Tools Used |
|---|---|
| Data Processing | Python, Pandas, NumPy |
| Configuration | YAML (`pathlib`-anchored project root resolution) |
| Feature Engineering | Review Recency, Review Count, Listing Value, Star Rating, Sentiment |
| NLP | TextBlob (per-review polarity scoring) |
| Machine Learning | Scikit-learn, K-Means, StandardScaler, PCA, Silhouette Score |
| Visualization | Matplotlib, Seaborn, Tableau Public / Desktop |
| Interactive App | Streamlit |
| Testing | Pytest |
| Version Control | GitHub |

---

## Repository Structure

```text
ECommerce-Customer-Segmentation-Engine/
│
├── dashboard/
│   ├── Customer_Segmentation_Dashboard.twbx
│   └── E-Commerce Customer Segmentation Dashboard.png
│
├── notebooks/
│   └── ECommerce_End_To_End_Master_Engine (1).ipynb
│
├── outputs/
│   ├── csv/
│   │   └── segment_output.csv
│   ├── reports/
│   │   ├── cluster_summary.csv
│   │   └── run_report.md
│   └── images/
│       ├── model_optimization_metrics.png
│       ├── pca_cluster_projection.png
│       └── strategic_cohort_heatmap.png
│
├── src/
│   ├── preprocessing.py                # Schema validation, cleaning, listing-level aggregation
│   ├── sentiment.py                    # Per-review TextBlob sentiment scoring
│   ├── clustering.py                   # Single-fit scaling, K-Means, PCA, silhouette selection
│   ├── visualization.py                # Diagnostic and cluster visual generation
│   └── pipeline.py                     # Root-anchored end-to-end orchestration
│
├── tests/
│   ├── test_clustering.py
│   └── test_preprocessing.py
│
├── app.py                              # Streamlit application with freshness & rebuild controls
├── config.yaml                         # Data source, output paths, and clustering features
├── requirements.txt
└── README.md
```

---

## Dataset and Analytical Scope

The workflow ingests a public Amazon UK e-commerce catalog sample (`uniq_id` product records). Because `uniq_id` identifies a marketplace product listing rather than a unique buyer account, all entities and metrics are modeled explicitly at the **product listing level**.

### Core Input Signals

| Source Field | Analytical Use |
|---|---|
| `uniq_id` | Product listing identifier (`Listing_ID`) |
| `price` | Listing price cleaned from currency symbols and price ranges |
| `customer_reviews` | Multi-segment review date, star rating, and review text |

### Derived Analytical Features

| Feature | Description |
|---|---|
| `Review_Recency_Days` | Days between the listing's observed review date and the dataset's maximum date (missing dates imputed via dataset median) |
| `Review_Count` | Count of observed review records per listing |
| `Average_Listing_Price` | Mean cleaned listing price (`£`) |
| `Aggregated_Listing_Value` | Sum of cleaned listing prices across observed records (`£`) |
| `Average_Rating` | Mean extracted star rating (`1.0` to `5.0`) |
| `Average_Sentiment` | Mean `TextBlob` polarity score computed across individual review strings (`-1.0` to `+1.0`) |
| `Sentiment_Label` | `Positive` (`> 0.05`), `Neutral` (`-0.05` to `0.05`), or `Negative` (`< -0.05`) |
| `Cluster_ID` / `Cluster_Label` | K-Means cluster assignment (`Cluster_0`, `Cluster_1`, `Cluster_2`) |
| `Strategic_Segment` | Centroid-verified business cohort label |

> **Data-design note:** This repository is built on a public product-catalog sample (`uniq_id` per product). To run customer-level RFM segmentation in production, swap the input source with order-level transaction logs containing `customer_id`, `order_id`, `order_date`, and `order_value`.

---

## Data Architecture

```text
Public E-Commerce Catalog Source
        ↓
Schema Validation, Price/Date Cleaning & Rolling Window Filter
        ↓
Listing-Level Feature Aggregation (Listing_ID)
        ↓
Per-Review NLP Sentiment Scoring (TextBlob)
        ↓
Zero-Variance Guard & Single-Fit StandardScaler
        ↓
K-Means Model Selection via Silhouette Score
        ↓
2D PCA Projection & Centroid-Verified Segment Mapping
        ↓
CSV/Markdown Reports, Packaged Tableau Workbook (.twbx) & Streamlit App
```

---

## Segmentation Methodology

### 1. Data Cleaning and Preparation (`src/preprocessing.py`)

- Validates required columns (`uniq_id`, `price`, `customer_reviews`) before processing.
- Cleans currency strings (`£`, `$`, price ranges) into numeric fields and imputes missing prices/ratings with medians.
- Parses multi-segment review dates and synchronizes analysis to a rolling 12-month window (`2015-04-13` to `2016-04-13`).
- Imputes missing review dates with the dataset median so missing timestamps are never treated as zero-day recency.

### 2. Document-Level NLP Sentiment Analysis (`src/sentiment.py`)

Each review string in a listing's `Reviews_List` is scored independently using `TextBlob` polarity before averaging (`Average_Sentiment`), avoiding polarity dilution from concatenating long texts:

- **Positive:** `Average_Sentiment > 0.05`
- **Neutral:** `-0.05 <= Average_Sentiment <= 0.05`
- **Negative:** `Average_Sentiment < -0.05`

### 3. K-Means Cluster Selection & Guardrails (`src/clustering.py`)

The clustering module evaluates candidate cluster counts from **K = 2** through **K = 6**:

1. Validates non-empty inputs and automatically drops zero-variance features (such as constant `Review_Count = 1.0` in single-review catalog snapshots).
2. Fits `StandardScaler` once and reuses the scaled feature matrix across model selection and final fitting.
3. Selects the optimal $K$ maximizing the Silhouette Score and computes 2D PCA coordinates (`PCA_1`, `PCA_2`).

### 4. Verified Run Results & Strategic Segment Mapping

From a verified pipeline execution across **2,789 product listings** (`£49,096.96` aggregated listing value, `+0.42` mean sentiment score, optimal **$K = 3$** with Silhouette Score **`0.3738`**):

| Cluster | Strategic Segment | Mean Listing Value | Mean Review Recency | Mean Sentiment | Recommended Business Focus |
|---|---|---|---|---|---|
| **Cluster 2** | **High-Value Flagship Listings** | `£196.48` | `233.3 days` | `+0.374` | Premium merchandising, stock protection, showcase placement |
| **Cluster 1** | **Core Catalog Listings** | `£14.19` | `142.3 days` | `+0.414` | Bundling, cross-sell recommendations, high-velocity promotions |
| **Cluster 0** | **Low-Sentiment / Attention Needed** | `£13.83` | `316.4 days` | `+0.434` *(lowest relative sentiment)* | Listing refresh, review solicitation, quality audit |

---

## Pipeline Outputs

Running `python src/pipeline.py` generates:

| Output | Description |
|---|---|
| `outputs/csv/segment_output.csv` | Listing-level dataset with recency, review count, listing values, sentiment, cluster IDs, PCA coordinates, and strategic segments |
| `outputs/reports/cluster_summary.csv` | Mean feature metrics grouped by `Strategic_Segment` |
| `outputs/reports/run_report.md` | Standalone run metrics summary (keeps `README.md` intact) |
| `outputs/images/` | Elbow/Silhouette diagnostic curve, 2D PCA scatter plot, and behavioral heatmap |
| `dashboard/` | Portable Tableau Packaged Workbook (`.twbx`) with embedded extract |
| `app.py` | Interactive Streamlit dashboard with data freshness banner, CSV upload, and pipeline rebuild trigger |

---

## Tableau Dashboard

![E-Commerce Customer Segmentation Dashboard](dashboard/E-Commerce%20Customer%20Segmentation%20Dashboard.png)

The packaged Tableau workbook translates the segmented output into an interactive executive view with embedded data extracts so it opens cleanly on any machine.

### Dashboard Capabilities

- Strategic segment distribution across product listings
- Aggregated listing value contribution by segment
- Behavioral metric comparison across cohorts
- Sentiment score distribution analysis
- Listing-level drill-down table

Open the portable Tableau packaged workbook here:

[`dashboard/Customer_Segmentation_Dashboard.twbx`](dashboard/Customer_Segmentation_Dashboard.twbx)

---

## Streamlit Analytics Application

The Streamlit interface (`app.py`) provides a local analytics hub with:

- **Sidebar Data & Pipeline Controls:** Displays exact file freshness (`Last updated` timestamp and row count), supports custom CSV uploads, and lets users trigger `run_master_pipeline()` directly from the UI.
- **Executive KPI Cards:** Total Listings Evaluated (`2,789`), Aggregated Listing Value (`£49,096.96`), Average Reviews per Listing (`1.0`), and Average Sentiment Score (`+0.42`).
- **Interactive Charts & Explorer:** Segment listing value distribution, sentiment boxplot by polarity label, and a filterable listing registry.

---

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/sharath-redddy/ECommerce-Customer-Segmentation-Engine.git
cd ECommerce-Customer-Segmentation-Engine
```

### 2. Create and Activate a Virtual Environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Compilation & Unit Tests

```bash
python -m compileall src tests app.py
python -m pytest -v
```

### 5. Run the End-to-End Pipeline

```bash
python src/pipeline.py
```

### 6. Launch the Streamlit Application

```bash
python -m streamlit run app.py
```

---

## Business Recommendations

1. **Protect High-Value Flagship Listings:** Prioritize inventory availability, rich product media, and top search placement for high-value catalog items (`£196.48` mean listing value).
2. **Scale Core Catalog Listings:** Use multi-item bundles, cross-sell recommendations, and seasonal promotions to increase basket size among recently reviewed budget/mid-tier items.
3. **Refresh Low-Sentiment / Stale Listings:** Audit listings with older review timestamps (`316.4` days mean recency) or lower relative sentiment (`+0.374` to `+0.434`) to improve product descriptions and encourage fresh verified reviews.
4. **Upgrade to Customer-Level Data in Production:** Connect an order-line table (`customer_id`, `order_id`, `order_date`, `order_value`) to extend the exact same pipeline to true customer lifetime value and churn-risk modeling.

---

## Author

**Sharath Reddy**  
Data Analytics | Machine Learning | Business Intelligence
