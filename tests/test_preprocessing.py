import numpy as np
import pandas as pd
import pytest
from src.preprocessing import DataPreprocessor


@pytest.fixture
def mock_config():
    return {
        "data": {
            "stream_url": "",
            "raw_path": "data/raw/test.csv",
        },
        "pipeline": {
            "rolling_months": 12,
        },
    }


def test_currency_and_price_cleaning(mock_config):
    processor = DataPreprocessor(mock_config)
    assert processor._clean_price("£15.99") == 15.99
    assert processor._clean_price("$45.00 - $50.00") == 45.00
    assert processor._clean_price(" 120.50 ") == 120.50
    assert np.isnan(processor._clean_price("Out of Stock/Free"))


def test_star_rating_extraction(mock_config):
    processor = DataPreprocessor(mock_config)
    assert processor._extract_rating("4.2 out of 5 stars") == 4.2
    assert processor._extract_rating("5.0 out of 5 stars // review details") == 5.0
    assert np.isnan(processor._extract_rating("No ratings present yet"))


def test_missing_required_columns_raises(mock_config):
    processor = DataPreprocessor(mock_config)
    processor.raw_df = pd.DataFrame({"uniq_id": ["P1"], "price": ["£10.00"]})
    with pytest.raises(ValueError, match="missing required columns"):
        processor.clean_and_filter()


def test_aggregate_listings_and_null_date_imputation(mock_config):
    processor = DataPreprocessor(mock_config)
    processor.raw_df = pd.DataFrame({
        "uniq_id": ["P1", "P1", "P2", "P3"],
        "price": ["£10.00", "£20.00", "£30.00", "£40.00"],
        "customer_reviews": [
            "on 01 December 2025 // 5.0 out of 5 stars // Great product",
            "on 15 December 2025 // 4.0 out of 5 stars // Good value",
            "on 31 December 2025 // 3.0 out of 5 stars // Average",
            "No valid date // 2.0 out of 5 stars // Missing date review",
        ],
    })
    cleaned = processor.clean_and_filter()
    aggregated = processor.aggregate_listings(cleaned)

    assert "Listing_ID" in aggregated.columns
    assert "Aggregated_Listing_Value" in aggregated.columns
    assert "Review_Recency_Days" in aggregated.columns
    assert "Review_Fields" in aggregated.columns

    p1_row = aggregated[aggregated["Listing_ID"] == "P1"].iloc[0]
    assert p1_row["Source_Record_Count"] == 2
    assert p1_row["Aggregated_Listing_Value"] == 15.0
    assert len(p1_row["Review_Fields"]) == 2

    assert "P3" in aggregated["Listing_ID"].values
    assert aggregated.set_index("Listing_ID").loc["P3", "Missing_Date_Record_Count"] == 1
