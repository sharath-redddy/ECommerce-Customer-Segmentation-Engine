import numpy as np
import pandas as pd
import pytest
from src.clustering import ListingSegmenter


@pytest.fixture
def mock_config():
    return {
        "pipeline": {
            "random_state": 42,
            "max_k": 4,
        },
        "features": {
            "clustering_cols": [
                "Review_Recency_Days",
                "Source_Record_Count",
                "Aggregated_Listing_Value",
                "Average_Sentiment",
            ]
        },
    }


@pytest.fixture
def mock_listing_data():
    np.random.seed(42)
    return pd.DataFrame({
        "Listing_ID": [f"Listing_{i}" for i in range(20)],
        "Review_Recency_Days": np.random.randint(1, 100, 20),
        "Source_Record_Count": np.random.randint(1, 15, 20),
        "Aggregated_Listing_Value": np.random.uniform(10.0, 500.0, 20),
        "Average_Sentiment": np.random.uniform(-1.0, 1.0, 20),
    })


def test_kmeans_and_pca_dimensions(mock_config, mock_listing_data):
    segmenter = ListingSegmenter(mock_config)
    chosen_k = segmenter.find_best_k(mock_listing_data)
    assert 2 <= chosen_k <= mock_config["pipeline"]["max_k"]

    output_df = segmenter.fit_clusters(mock_listing_data)
    assert "Cluster_ID" in output_df.columns
    assert "Cluster_Label" in output_df.columns
    assert "Strategic_Segment" in output_df.columns
    assert "PCA_1" in output_df.columns
    assert "PCA_2" in output_df.columns
    assert not segmenter.cluster_profiles.empty


def test_small_dataset_raises_value_error(mock_config):
    segmenter = ListingSegmenter(mock_config)
    tiny_df = pd.DataFrame({
        "Listing_ID": ["L1", "L2"],
        "Review_Recency_Days": [5, 10],
        "Source_Record_Count": [1, 2],
        "Aggregated_Listing_Value": [20.0, 40.0],
        "Average_Sentiment": [0.5, -0.2],
    })
    with pytest.raises(ValueError, match="Dataset too small"):
        segmenter.find_best_k(tiny_df)


def test_constant_feature_handled_gracefully(mock_config, mock_listing_data):
    mock_listing_data["Source_Record_Count"] = 1  # Zero-variance column
    segmenter = ListingSegmenter(mock_config)
    chosen_k = segmenter.find_best_k(mock_listing_data)
    output_df = segmenter.fit_clusters(mock_listing_data)
    assert 2 <= chosen_k <= 4
    assert len(output_df) == 20


def test_high_price_and_lower_sentiment_can_coexist(mock_config):
    profiles = pd.DataFrame({'Aggregated_Listing_Value': [14, 15, 196], 'Average_Sentiment': [.5, .4, .1]})
    labels = ListingSegmenter(mock_config)._assign_profile_labels(profiles)
    assert 'Higher priced / Lower relative sentiment' in labels[2]
    assert 'Higher priced' not in labels[1]
