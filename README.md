# E-Commerce Listing Intelligence & Segmentation Engine

An end-to-end machine learning and business intelligence project that segments historical Amazon product listings using review recency, listing prices and review-field sentiment. The engine combines a configurable Python pipeline, unsupervised learning, automated testing, and interactive Streamlit and Tableau dashboards.

![Python](https://img.shields.io/badge/Python-3.13-blue) ![ML](https://img.shields.io/badge/ML-K--Means-orange) ![Tests](https://img.shields.io/badge/Tests-9%20passed-brightgreen) ![BI](https://img.shields.io/badge/BI-Tableau%20%7C%20Streamlit-blue)

## Project highlights

| Metric | Result |
| --- | ---: |
| Unique product listings | 5,802 |
| Selected number of clusters | 2 |
| Silhouette score | 0.4606 |
| Automated tests | 9/9 passed |
| Historical review window | 13 Apr 2015 – 13 Apr 2016 |
| Real-data pipeline execution | Successful |

## Problem statement

Large product catalogs can be difficult to explore without a structured view of listing attributes and review activity. This project groups listings with similar analytical profiles and presents the results through interactive dashboards to support exploratory merchandising and review-monitoring decisions.

The unit of analysis is a **product listing**, not an individual customer. The project does not estimate revenue, customer lifetime value, or purchasing frequency.

## System architecture

```mermaid
flowchart TD
    A[Amazon source CSV] --> B[Schema validation and preprocessing]
    B --> C[Listing-level feature engineering]
    C --> D[TextBlob sentiment analysis]
    D --> E[Feature scaling and variance checks]
    E --> F[K-Means and silhouette-based K selection]
    F --> G[Cluster profiles and PCA visualization]
    G --> H[CSV, reports and analytical figures]
    H --> I[Streamlit dashboard]
    H --> J[Tableau dashboard]
```

## Technology stack

| Layer | Tools |
| --- | --- |
| Programming | Python |
| Data processing | pandas, NumPy |
| Natural language processing | TextBlob |
| Machine learning | scikit-learn, K-Means, StandardScaler, PCA |
| Visualization | Matplotlib, Seaborn |
| Interactive analytics | Streamlit, Tableau Public |
| Configuration | YAML |
| Testing | pytest |
| Development | VS Code, Git, GitHub |

## Dataset

The pipeline uses the historical `amazon_co-ecommerce_sample.csv` dataset available from this [source repository](https://github.com/Arham-Aalam/ML-progress). The configured [CSV source](https://raw.githubusercontent.com/Arham-Aalam/ML-progress/master/amazon_co-ecommerce_sample.csv) is downloaded when a local raw file is unavailable.

Required source columns: `uniq_id`, `price`, `customer_reviews`. The observed run uses a 12-month window relative to the latest parsed review date, rather than the current date. Missing dates are retained and handled separately.

## Analytical methodology

1. Validate the source schema and clean prices, review dates and ratings.
2. Retain missing-date records and impute dates using the median of available retained dates; disclose missing-date counts. If no dates are available, recency defaults to zero.
3. Aggregate records into one row per listing ID. Missing prices and ratings use median-based imputation with configured code fallbacks.
4. Score nonempty source review fields using TextBlob polarity and average the scores per listing. Empty review fields default to zero; this is not evidence of neutral opinion.
5. Standardize clustering features and exclude constant features. Evaluate valid candidate values of K from 2 to 6 (subject to sample size) using silhouette scores and select the highest-scoring candidate.
6. Fit K-Means using a fixed random seed, calculate cluster profiles, and generate PCA coordinates for visualization.
7. Export the segmented dataset, reports and visualizations for dashboard consumption.

### Feature definitions

| Feature | Definition |
| --- | --- |
| `Review_Recency_Days` | Days relative to the latest parsed source date, using the most recent retained/imputed record date per listing |
| `Source_Record_Count` | Number of retained source rows per listing; not an individual review count |
| `Aggregated_Listing_Value` | Mean source listing price; not transaction revenue |
| `Average_Sentiment` | Mean polarity of nonempty source review fields, with a zero fallback |
| `Average_Rating` | Mean extracted or imputed star rating; descriptive only |
| `Missing_Date_Record_Count` | Number of retained source records with missing parsed dates |
| `PCA_1`, `PCA_2` | Projection coordinates for visualization |

`Source_Record_Count` was constant at 1.0 in the reported run and was automatically excluded from model training. The active clustering features were review recency, listing value and sentiment.

## Experimental results

The pipeline successfully completed on the original source dataset in the reported Windows run on 6 December 2026. The selected K-Means model achieved a silhouette score of **0.4606**, indicating moderate separation, not predictive accuracy.

| Metric | Recent Review Activity (C0) | Older Review Activity (C1) |
| --- | ---: | ---: |
| Listings | 4,870 | 932 |
| Share | 83.94% | 16.06% |
| Mean review recency | 153.98 days | 317.26 days |
| Mean listing price (GBP assumed) | £18.63 | £18.87 |
| Mean sentiment | 0.4314 | 0.4292 |
| Mean source record count | 1.00 | 1.00 |

The review-recency difference is approximately 163 days, while the mean price and sentiment differences are small. Review recency is therefore the clearest observed difference between the reported cluster means. Both clusters have positive mean sentiment; this does not establish that every listing has positive reviews.

**Label consistency:** Tableau uses the descriptive aliases above. The current Python implementation generates relative price/sentiment labels (`Strategic_Segment`), so CSV and Streamlit labels may differ. Cluster identifiers are run-specific; aliases should be revalidated after retraining rather than assumed to be permanent.

## Dashboards

### Tableau

The E-Commerce Listing Intelligence Dashboard presents listing counts, mean listing value, mean sentiment, segment distribution and listing-level details. The reported dashboard contains 5,802 listings across two segments.

![Tableau dashboard](dashboard/dashboard_preview.png)
[Open packaged Tableau workbook](dashboard/ECommerce_Listing_Intelligence_Dashboard.twbx)


The underlying prices are assumed to be GBP and no exchange-rate conversion is performed. If Tableau displays a rupee symbol, it is a display-format discrepancy and must not be interpreted as INR values. Workbook portability should be verified by opening the packaged workbook without access to the original CSV.

### Streamlit

The Streamlit application provides interactive listing-level analysis using the corrected segmentation CSV. Launch it locally with the command in the setup section and open `http://localhost:8501`.

## Repository structure

```text
.
├── app.py
├── config.yaml
├── requirements.txt
├── README.md
├── src/
│   ├── preprocessing.py
│   ├── sentiment.py
│   ├── clustering.py
│   ├── visualization.py
│   └── pipeline.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_clustering.py
│   └── test_pipeline.py
├── notebooks/
│   └── Listing_Intelligence.ipynb
├── data/raw/                 # Local source CSV, if supplied
├── outputs/                 # Generated by the pipeline
│   ├── csv/
│   ├── reports/
│   └── images/
├── dashboard/               # Updated Tableau exports, when saved
└── legacy/                  # Historical artifacts, not current results
```

## Installation and execution

Run the following commands from the repository root in Windows PowerShell. Python 3.13 was used in the reported successful run.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe src/pipeline.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If the source download fails, place the original CSV at `data/raw/amazon_ecommerce_raw.csv` and rerun the pipeline. Paths, the rolling window, candidate K limit, random seed and clustering feature list can be adjusted in `config.yaml`.

## Generated artifacts

A successful pipeline run generates the following files:

| Artifact | Purpose |
| --- | --- |
| `outputs/csv/segment_output.csv` | Listing-level segmentation data |
| `outputs/reports/cluster_summary.csv` | Cluster profile summary |
| `outputs/reports/run_report.md` | Pipeline execution report |
| `outputs/images/model_optimization_metrics.png` | Elbow and silhouette diagnostics |
| `outputs/images/pca_cluster_projection.png` | Two-dimensional cluster projection |
| `outputs/images/strategic_cohort_heatmap.png` | Comparative cluster feature profiles |

The notebook uses the modular pipeline. Historical artifacts in `legacy/` should not be confused with current results.

## Testing and validation

The reported local execution completed with `9 passed in 47.97s`. Tests cover preprocessing, missing-date handling, clustering/profile-label logic and synthetic-data pipeline integration. The original dataset pipeline also completed and the Streamlit server launched successfully. Tableau screenshots confirmed the listing counts, average listing values and sentiment profiles. The latest exported workbook, generated figures and post-warning-fix source files have not been independently re-audited.

## Business applications

- Compare historical product-listing profiles and review activity.
- Identify groups with older recorded review activity for further investigation.
- Explore price and sentiment patterns across listings.
- Formulate merchandising hypotheses and communicate results through BI dashboards.

## Limitations and future improvements

- The dataset does not contain verified customer identities, sales transactions, inventory, profit margins or conversion rates. Traditional customer RFM analysis and revenue attribution are not supported.
- Individual review boundaries are not validated; sentiment is calculated at the source-field level, not per individual review.
- Review recency depends on the first parseable source-field date and missing-date imputation. It is not necessarily the actual latest individual review date.
- Historical results from 2015–2016 do not describe current marketplace conditions.
- Silhouette-based selection is an internal clustering diagnostic; cluster stability and external business utility need further evaluation.
- Future work includes verified review parsing, recency-aware automated segment names, consistent currency formatting, clustering stability checks and independent packaged-workbook validation.

## Conclusion

This project demonstrates a reproducible listing-level analytics workflow that integrates data preprocessing, NLP, unsupervised machine learning, automated tests and business intelligence. Its main observed finding is a substantial difference in historical review recency between the two identified listing groups.

