import os
import logging
from datetime import datetime
import numpy as np
import pandas as pd

logger = logging.getLogger("Pipeline")

REQUIRED_COLUMNS = {"uniq_id", "price", "customer_reviews"}


class DataPreprocessor:
    def __init__(self, config: dict):
        self.config = config
        self.raw_df = pd.DataFrame()

    def _validate_schema(self, df: pd.DataFrame) -> None:
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    def load_data(self) -> pd.DataFrame:
        url = self.config["data"]["stream_url"]
        logger.info(f"Downloading data from: {url}")
        raw_path = self.config["data"]["raw_path"]
        self.raw_df = pd.read_csv(raw_path if os.path.exists(raw_path) else url)
        self._validate_schema(self.raw_df)

        raw_path = self.config["data"]["raw_path"]
        raw_dir = os.path.dirname(raw_path)
        if raw_dir:
            os.makedirs(raw_dir, exist_ok=True)
        self.raw_df.to_csv(raw_path, index=False)
        return self.raw_df

    def _clean_price(self, val) -> float:
        try:
            return float(str(val).split("-")[0].replace("£", "").replace("$", "").strip())
        except (ValueError, TypeError):
            return np.nan

    def _extract_rating(self, val) -> float:
        try:
            text = str(val)
            if "out of 5 stars" in text:
                return float(text.split("out of 5 stars")[0].split("//")[-1].strip())
            return np.nan
        except (ValueError, TypeError):
            return np.nan

    def _parse_dates(self, val):
        try:
            parts = [p.strip() for p in str(val).split("//")]
            for part in parts:
                date_str = part.replace("on", "").strip()
                date_str = date_str.replace("Nov.", "November").replace("Dec.", "December").replace("Sept.", "September")
                for fmt in ("%d %B %Y", "%d %b %Y", "%B %d, %Y", "%Y-%m-%d"):
                    try:
                        return datetime.strptime(date_str, fmt)
                    except ValueError:
                        continue
            return pd.NaT
        except (ValueError, TypeError):
            return pd.NaT

    def clean_and_filter(self) -> pd.DataFrame:
        if self.raw_df.empty:
            raise ValueError("Raw dataset is empty.")
        self._validate_schema(self.raw_df)

        df = self.raw_df.copy()
        df["Price"] = df["price"].apply(self._clean_price)
        df["Star_Rating"] = df["customer_reviews"].apply(self._extract_rating)
        df["Review_Date"] = df["customer_reviews"].apply(self._parse_dates)
        df["Review_Text"] = df["customer_reviews"].fillna("").astype(str).str.strip()

        median_price = df["Price"].median() if not df["Price"].isnull().all() else 49.99
        df["Price"] = df["Price"].fillna(median_price)
        df["Star_Rating"] = df["Star_Rating"].fillna(df["Star_Rating"].median() if not df["Star_Rating"].isnull().all() else 4.0)

        valid_dates = df["Review_Date"].dropna()
        if not valid_dates.empty:
            max_date = valid_dates.max()
            rolling_months = self.config.get("pipeline", {}).get("rolling_months", 12)
            start_date = max_date - pd.DateOffset(months=rolling_months)
            df = df[df["Review_Date"].isna() | ((df["Review_Date"] >= start_date) & (df["Review_Date"] <= max_date))].copy()
            logger.info(f"Timeline synchronized: {start_date.date()} to {max_date.date()}")

        df = df.rename(columns={"uniq_id": "Listing_ID"})
        return df

    def aggregate_listings(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            raise ValueError("Filtered dataset is empty; cannot aggregate listings.")

        df = df.copy()
        valid_dates = df["Review_Date"].dropna()
        if not valid_dates.empty:
            max_date = valid_dates.max()
            median_date = valid_dates.median()
            df["Date_Missing"] = df["Review_Date"].isna()
            df["Review_Date"] = df["Review_Date"].fillna(median_date)
            df["Review_Recency_Days"] = (max_date - df["Review_Date"]).dt.days.astype(float)
        else:
            logger.warning("No parseable review dates found in dataset; defaulting Review_Recency_Days to 0.0.")
            df["Date_Missing"] = True
            df["Review_Recency_Days"] = 0.0

        listing_df = (
            df.groupby("Listing_ID")
            .agg(
                Review_Recency_Days=("Review_Recency_Days", "min"),
                Source_Record_Count=("Price", "size"),
                Missing_Date_Record_Count=("Date_Missing", "sum"),
                Average_Listing_Price=("Price", "mean"),
                Aggregated_Listing_Value=("Price", "mean"),
                Average_Rating=("Star_Rating", "mean"),
            )
            .reset_index()
        )

        # Preserve source review fields; individual review boundaries are unverified
        reviews_mapping = (
            df.groupby("Listing_ID")["Review_Text"]
            .apply(lambda texts: [t for t in texts if t])
            .to_dict()
        )
        listing_df["Review_Fields"] = listing_df["Listing_ID"].map(reviews_mapping)
        return listing_df
