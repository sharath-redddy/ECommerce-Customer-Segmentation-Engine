import logging
import os
import sys
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocessing import DataPreprocessor
from sentiment import SentimentAnalyzer
from clustering import ListingSegmenter
from visualization import PipelineVisualizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("Pipeline")


def _resolve_path(path_str: str) -> str:
    p = Path(path_str)
    return str(p if p.is_absolute() else PROJECT_ROOT / p)


def run_master_pipeline(config_path: str = "config.yaml") -> None:
    resolved_config = _resolve_path(config_path)
    logger.info(f"Starting product listing segmentation pipeline using config: {resolved_config}")

    with open(resolved_config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Resolve all relative config paths against PROJECT_ROOT
    config["data"]["raw_path"] = _resolve_path(config["data"]["raw_path"])
    config["data"]["output_csv"] = _resolve_path(config["data"]["output_csv"])
    config["data"]["output_summary"] = _resolve_path(config["data"]["output_summary"])
    config["data"]["output_run_report"] = _resolve_path(
        config["data"].get("output_run_report", "outputs/reports/run_report.md")
    )
    config["data"]["output_img_dir"] = _resolve_path(config["data"]["output_img_dir"]) + os.sep

    preprocessor = DataPreprocessor(config)
    preprocessor.load_data()
    raw_clean = preprocessor.clean_and_filter()
    listing_profiles = preprocessor.aggregate_listings(raw_clean)

    analyzer = SentimentAnalyzer()
    listing_profiles = analyzer.calculate_sentiment(listing_profiles)

    segmenter = ListingSegmenter(config)
    segmenter.find_best_k(listing_profiles)
    final_segmented_data = segmenter.fit_clusters(listing_profiles)

    visualizer = PipelineVisualizer(config)
    visualizer.generate_plots(final_segmented_data, segmenter)

    # Save final analytical dataset
    os.makedirs(os.path.dirname(config["data"]["output_csv"]), exist_ok=True)
    final_segmented_data.to_csv(config["data"]["output_csv"], index=False)
    logger.info(f"Saved segmented dataset to: {config['data']['output_csv']}")

    # Save cluster summary report
    os.makedirs(os.path.dirname(config["data"]["output_summary"]), exist_ok=True)
    cluster_summary = (
        final_segmented_data.groupby("Strategic_Segment")
        .agg(
            Listing_Count=("Listing_ID", "count"),
            Mean_Review_Recency_Days=("Review_Recency_Days", "mean"),
            Mean_Review_Count=("Review_Count", "mean"),
            Mean_Aggregated_Listing_Value=("Aggregated_Listing_Value", "mean"),
            Mean_Average_Sentiment=("Average_Sentiment", "mean"),
        )
        .round(4)
    )
    cluster_summary.to_csv(config["data"]["output_summary"])
    logger.info(f"Saved cluster summary report to: {config['data']['output_summary']}")

    # Save run metrics to a dedicated report file (never overwrite README.md)
    total_value = final_segmented_data["Aggregated_Listing_Value"].sum()
    flagship = final_segmented_data[
        final_segmented_data["Strategic_Segment"] == "High-Value Flagship Listings"
    ]
    flagship_share_pct = (flagship["Aggregated_Listing_Value"].sum() / total_value * 100) if total_value > 0 else 0.0
    best_sil = max(segmenter.silhouette_scores.values()) if segmenter.silhouette_scores else 0.0

    report_content = f"""# Pipeline Run Summary

- **Total Listings Evaluated**: {final_segmented_data['Listing_ID'].nunique():,}
- **Optimal K Selected**: {segmenter.best_k}
- **Best Silhouette Score**: {best_sil:.4f}
- **Identified Segments**: {final_segmented_data['Strategic_Segment'].nunique()}
- **High-Value Flagship Listings Share**: {flagship_share_pct:.1f}% of aggregated catalog listing value
"""
    os.makedirs(os.path.dirname(config["data"]["output_run_report"]), exist_ok=True)
    with open(config["data"]["output_run_report"], "w", encoding="utf-8") as f:
        f.write(report_content)
    logger.info(f"Saved pipeline run report to: {config['data']['output_run_report']}")


if __name__ == "__main__":
    run_master_pipeline()
